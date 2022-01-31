We agree to move one step at a time: step 1 is: introduce 1-d vectors only.

### What do delta ops for vectors look like?

Currently:
```Haskell 
(x1, x2, x3) + (y1, y2, y3) = (x1 + y1, x2 + y2, x3 + y3)

type Dual f =  f x Delta

(+) :: ((Dual Float, Dual Float, Dual Float), (Dual Float, Dual Float, Dual Float))
      -> (Dual Float, Dual Float, Dual Float)
((x1, dx1), (x2, dx2), (x3, dx3)) + ((y1, dy1), (y2, dy2), (y3, dy3)) = 
  ((x1 + y1, dx1 `Add` dy1), (x2 + y2, dx2 `Add`  dy2), (x3 + y3, dx3 `Add`  dy3))

(.) :: ((Dual Float, Dual Float, Dual Float), (Dual Float, Dual Float, Dual Float))
    -> Dual Float
(x1, x2, x3) . (y1, y2, y3)^T = (x1.y1 + x2.y2 + x3.y3)
((x1, dx1), (x2, dx2), (x3, dx3)) . ((y1, dy1), (y2, dy2), (y3, dy3)) 
= (x1*y1 + x2*y2 + x3*y3, (x1*dy1 + y1*dx1 + x2*dy2 + y2*dx2 + x3*dy3 + y3*dx3))
= (..., (x1*dy1 + x2*dy2 + x3*dy3 + y1*dx1 + y2*dx2 + y3*dx3))
= (...,  ((x `Dot` dy) `Add` (y  `Dot` dx)))

Dot :: Vector Float -> Vector Delta -> Delta     -- Like Scale
Dot (x1..xn) (d1..dn) = (x1 `Scale` d1) `Add` ... `Add` (xn `Scale` dn)
```

Soon (using 8.3)

```
(xv, dxv) + (yv, dyv) = (xv + xy, dxv + dyv)
(xv, dxv) . (yv, dyv) = (xv . yv, dxv . yv + xv . dyv)


eval x (Dot vec u) = evalV (x * vec) u

evalV :: Vector R -> Vector Delta -> ...
```

I needed to add two more constructor to `Delta`:

```Haskell
  Konst :: Delta r -> Int -> Delta (Data.Vector.Storable.Vector r)
  Seq :: Data.Vector.Vector (Delta r) -> Delta (Data.Vector.Storable.Vector r)
```

See the discussion and code. `Konst` can be defined in terms of `Seq`, so if benchmarks prove this does not degrade performance, only `Seq` is going to stay. At some point I will try here to derive whatever needs deriving for `Seq` and the operation that uses it, in a semi-formal way. Ideas for a better operation than `Seq` are welcome. The context in which it's used in MNIST is performing many dot product operations on a lot of `Delta (Data.Vector.Storable.Vector r)` vectors, thus obtaining `Data.Vector.Vector (Delta r)` vector of their results and then applying `Seq` to be able to return from the scalar-delta level to the vector-delta level and continue the operations (basically, we hack around the lack of a particular matrix-delta operation returning a vector-delta).

--

Let's venture to matrix operations to see which of the vector operations above are useful and if/how they can be generalized. Let me derive the derivative of operation

```Haskell
#> :: Matrix t -> Data.Vector.Storable.Vector t -> Data.Vector.Storable.Vector t
```

from

https://hackage.haskell.org/package/hmatrix-0.20.2/docs/Numeric-LinearAlgebra.html#v:-35--62-

because I know this operation is required for MNIST.

**Mikolaj says**: Unfortunately, the [[previous version | Wrong DotL]] I described here was too simple and neither type-checked nor matched existing hmatrix operations. Below is the simplest version that tests OK that I managed to come up with so far. It suffices for MNIST, though it's slow and I need more tests to be sure it's correct. I hope it can be simplified and also sped up.

--

Let v be a vector and m be a matrix (v1, v2, v3). Without matrix `Delta` constructors, I emulate this operation as

```Haskell
m #> v
== (v1, v2, v3) #> v
== deltaSeq (v1 <.> v, v2 <.> v, v3 <.> v)
```

Let's consider the second component of the dual number, using the emulation above. 

```Haskell
derivative ((m, dm) #> (v, dv))
== derivative (((v1, v2, v3), (dv1, dv2, dv3)) #> (v, dv))
== Seq ( Add (Dot v dv1) (Dot v1 dv)
       , Add (Dot v dv2) (Dot v2 dv)
       , Add (Dot v dv3) (Dot v3 dv) )
== Add (Seq ( Dot v dv1
            , Dot v dv2
            , Dot v dv3 ))
       (Seq ( Dot v1 dv
            , Dot v2 dv
            , Dot v3 dv ))
```

So perhaps let's introduce the following two new `Delta` constructors

```Haskell
DotL :: Matrix r -> Delta (Matrix r) -> Delta (Data.Vector.Storable.Vector r)
SeqL :: Data.Vector.Vector (Delta (Data.Vector.Storable.Vector r))-> Delta (Matrix r)
```

where `DotL l d` behaves similarly as

```Haskell
Seq (Dot l1 d1, Dot l2 d2, Dot l3 d3)
```

so that

```Haskell
derivative ((m, dm) #> (v, dv))
== Add (DotL (asRow v) dm)
       (DotL m (SeqL (V.replicate (rows m) dv)))
```

Here `asRow` turns vector `v` into a matrix with a single row, which is then auto-adapted (the row is copied as many times as needed) when multiplying, which lets as avoid replicating the vector in the forward pass, where the memory pressure is the highest. The `rows` function gives the number of rows of a matrix. We didn't avoid replicating the delta-expression of the vector, because out `SeqL` doesn't implement any auto-adaptation mechanism, but the delta-expression is tiny, because its size does not depend on the size of the vector which derivative it represents.

It's clear that `Dot` and `DotL` are the same algebraic operation once we generalize to arbitrary vector spaces. But in Haskell we need the explicit type conversions `Seq` and `SeqL` and also we have two efficient concrete data types, `Data.Vector.Storable.Vector` and `hmatrix.Matrix`, so the generality is lost. We can't just replace the datatypes with lists of lists of scalars and be done. Similarly, a vector of vectors is not the same as a matrix and, especially, a vector of deltas of vectors is terribly more costly than a single delta of a matrix. We have no guarantees that matrices are close to square, so the vector of vectors representation of a matrix may sometimes have O(n) elements (not O(sqrt(n)), in which case, assuming that a program consists of a constant number of matrix (of size n) operations, a vector of deltas of vectors using `Dot` incurs O(n) space and time overhead, instead of O(1) for a delta of matrix using `DotL`).

What other matrix operations ML uses (e.g., any of the other fancy matrix products?)? Can we express their derivatives efficiently with the only `Delta` operations above? What algebraic structure is emerging from this exercise? Or should we not expect any?


----------------------------------

# Discussion area

**Mikolaj says**: We don't have any discussion feature as part of the wiki, so perhaps let's discuss here, mentioning who says what? If that's not a good fit, let's consider other methods at https://github.com/Mikolaj/mostly-harmless/discussions/15

**Mikolaj says**: as a user of `Delta` that implements a simple MNIST neural network, I need to be able to express (the gradients of) the following machinery (I mention only the operations on vectors, there are a couple more on matrices or matrices and vectors).

Cross-entropy function that takes vectors `res` and `targ` to

    -(log res <.> targ)

where `(<.>)` is dot product.

Soft-max activation function that takes vector x to

    konst (1 / sumElements (exp x)) k * (exp x)

where `konst r k` produces a vector of `k` elements `r` and `sumElements` is exactly what you'd expect (the names are from the `hmatrix` library).

The gradient of `konst` is something close to `sumElements` and vice versa and the gradient of `(<.>)` may be a sum of scaled gradients of its arguments, but I'm not clear by what we are scaling (e.g., by sum of elements of the argument vectors)?

**Mikolaj says**: Oh, actually the derivation at the top of this page clearly shows the gradients of the vectors are scaled by the very argument vectors, as in my abandoned implementation on branch `hTensor`:

```Haskell
(<.>!) :: Coord r
       => DualDelta (Array r) -> DualDelta (Array r) -> DualDelta (Array r)
(<.>!) (D u u') (D v v') =
  let uV = asVector u
      vV = asVector v
  in D (Util.scalar $ uV <.> vV) (Add (Scale v u')  -- probably too naive
                                      (Scale u v'))
```

**Mikolaj says**: On this branch I'm tracking in this file the extension of `Delta`:

https://github.com/Mikolaj/horde-ad/blob/delta-vector/src/HordeAd/Delta.hs

and at the bottom of this file (starting with "Copied from branch hTensor") I try to use and typecheck what's being added:

https://github.com/Mikolaj/horde-ad/blob/delta-vector/src/HordeAd/DualDelta.hs

**Mikolaj says**: Since `sumElements` can be expressed as a dot product with a vector containing only ones and `konst` can be expressed by scaling such a vector with a scalar and since we can provide such a vector (probably one for each length? that makes it problematic) even just as a dummy variable, we only need one more operation to cover our vector needs: scaling a vector by a scalar. That's the simplest example of an operation between entities with different rank. However, in this case we can avoid any such operation by providing `konst` primitive instead.  Is there any trick to avoid providing both the operation and `konst`?

**Mikolaj says**: Actually, `Dot` as defined above wouldn't typecheck with my code from branch `hTensor`, because it operates on a "vector of deltas", while what we require for performance is "delta of vectors", that is, delta expression that represents the gradient of an operation on vector(s). Citing section 8.3: "another alternative might be to treat Vector R (and perhaps multi-dimensional versions) as new, primitive, differentiable data types alongside R".

**Mikolaj says**: After switching from

```Haskell
  | Dot (Data.Vector.Vector r) (Data.Vector.Vector (Delta r))
```

to

```Haskell
  | Dot (Data.Vector.Vector r) (Delta (Data.Vector.Vector r))
```

I've got the following to typecheck

```Haskell
(<.>!) :: DualDelta (Data.Vector.Vector r)
       -> DualDelta (Data.Vector.Vector r)
       -> DualDelta r
(<.>!) (D u u') (D v v') = D (u <.> v) (Add (Dot v u') (Dot u v'))
```

But I haven't changed the sketch at the top, because perhaps we want to finish defining the easier (?) "vector of deltas" first.

**Mikolaj says**: And with "delta of vectors", defining `evalV` is suspiciously easy (and the whole library typechecks fine). What remains is to decide where to put, in the array resulting from the evaluation of delta, the parameters of vector type (and of vector of vectors type, etc.):

https://github.com/Mikolaj/horde-ad/blob/77fb8dc5dc121bc8390bd59d0f3a3de55943f42e/src/HordeAd/Delta.hs#L70-L86

Seriously, the code doesn't inline? Github must be abandoning wiki interface in favour of discussions interface. Here's the code:

```Haskell
  let eval :: r -> Delta r -> ST s ()
      eval !r = \case
        Zero -> return ()
        Scale k d -> eval (k * r) d
        Add d1 d2 -> eval r d1 >> eval r d2
        Var (DeltaId i) -> VM.modify store (+ r) i
        Dot vr vd -> evalV (V.map (* r) vr) vd
      evalV :: Num a
            => Data.Vector.Vector a
            -> Delta (Data.Vector.Vector a)
            -> ST s ()
      evalV !vr = \case
        Zero -> return ()
        Scale k d -> evalV (V.zipWith (*) k vr) d
        Add d1 d2 -> evalV vr d1 >> evalV vr d2
        Var (DeltaId i) -> undefined   -- fails: VM.modify store (+ vr) i
        Dot vr2 vd2 -> evalV (V.map (V.zipWith (*) vr) vr2) vd2
```

**Mikolaj says**: I think the vectors of vectors of vectors is not a good idea. It's neither convenient (matrices are), nor fast (such general vectors can't be unboxed) nor really general (what about sums, tuples, lists, `Traversable`, other kinds of vectors, sparse matrices, etc.). So I've settled on only scalars and unboxed vectors of scalars, which simplified things a lot. The bad outcome is that `Dot` on the level of vectors has to error out (but it can't be expressed by the user without abusing `Unbox` instances, so this is safe enough). I will work out implementation details, typecheck, test, benchmark and see if we missed anything.

If needed, instead of paramtererized `Delta`, we can have two copies of monomorphic `Delta`, one for scalars, one for vectors, which would permit omission of the nonsensical `Dot`. But that would also require two copies of the dual numbers type and of the `Num` and other operations on it, etc. Not worth it, I guess.

**Mikolaj says**: I now think what I've written above

```Haskell
(<.>!) :: DualDelta (Data.Vector.Vector r)
       -> DualDelta (Data.Vector.Vector r)
       -> DualDelta r
(<.>!) (D u u') (D v v') = D (u <.> v) (Add (Dot v u') (Dot u v'))
```

is wrong, because types don't match. This would be fine for a derivative, but we need gradients and the result type of the gradient should be a vector, not a scalar, because the domain of the function is not scalar. And `Dot` produces scalars, so it can't work.

The `u'` component of the dual number should be a scalar infinitesimal, because that's what we get from the result of the function we differentiate and we calculate by how much we should wiggle the vectors to perturb the scalar result as much as what we got in `u'`. And the answer is some kind of multiplication of our input vector `u` by the scalar `u'`, resulting in a vector. I don't think we have enough tools in `Delta` to do that multiplication yet. Let me point that out in the main text.

**Mikolaj says**: No, I think I panicked. We define forward derivatives, but then compute through them backwards. So it's fine that types of individual derivatives defined for operators, such as dot product, are not right for a gradient. Here's the text I removed from the derivation section, which I now hope is wrong:

> However, this is a forward derivative and we need a gradient (the result type should be a vector, because the domain of dot product is not scalar, see discussion below). For the gradient, we need something else than `Dot`, some other kind of scaling that produces a vector (in the `Delta` component of the dual number) from a scalar (in the `Delta` realm) and a vector (in the constants/scalars realm). But `Dot` will be useful as well later on, at least to compute the sum of elements of a vector in the `Delta` realm, for the derivative of `konst`, if I'm not mistaken.

**Mikolaj says**: I've implemented two more vector operations needed for MNIST (now probably only matrix-vector multiplication remains, the one that implements application of a linear transformation represented by the matrix to the vector):

```Haskell
konst' :: Numeric r
       => DualDelta r -> Int -> DualDelta (Data.Vector.Storable.Vector r)
konst' (D u u') n = D (konst u n) (Konst u' n)

sumElements' :: Numeric r
             => DualDelta (Data.Vector.Storable.Vector r) -> DualDelta r
sumElements' (D u u') = D (sumElements u) (Dot (konst 1 (V.length u)) u')
```

These are quite likely wrong, because I didn't derive them in any principled way and also because I operate under the premise that the user defines forward derivatives (not gradients) in the second field of dual numbers, which may be contrived. To define the derivatives, I needed one more `Delta` constructor called `Konst`, which I'm appending to the top of the document together with its signature, for future work.

Now our functions take a pair --- an unboxed vector of scalar parameters and a normal vector of vector parameters. Similarly, the returned gradient is of this form. I haven't tested the code and I will probably need the matrix operation (and the engine extended to a third tuple component, a vector of matrices) to test it properly. Performance is down 10%, 5% of which may be recoverable (but I count on 30 times speedup once we are done extending `Delta`).

**Mikolaj says**: Preliminary tests of the delta-vector functionality: I've introduced a single dot product to one of three layers of the MNIST neural network (the first and widest hidden level, so most of the parameters went from the scalar component to the vector component), keeping everything else the same (I can't introduce more without adding matrix deltas or a `Delta` operation that transforms a vector of deltas into a delta of vector) and it runs and a preliminary benchmark is 4 times faster.

**Mikolaj says**: I've implemented one more vector operation needed for MNIST and to do that I needed one more `Delta` constructor called `Seq`, which I'm appending to the top of the document together with its signature, for future work. Here's the operation:

```Haskell
deltaSeq :: Numeric r
         => Data.Vector.Vector (DualDelta r)
         -> DualDelta (Data.Vector.Storable.Vector r)
deltaSeq v = D (V.convert $ V.map (\(D u _) -> u) v)  -- I hope this fuses
               (Seq $ V.map (\(D _ u') -> u') v)
```

I didn't derive it in any principled way, but I've rewritten with it the fully connected MNIST neural net avoiding even a single operation on scalars and it trains well, so I think it's correct. It also puts me at ease that the the premise that the user defines forward derivatives (and not gradients) in the second field of dual numbers is in fact correct. 

Preliminary benchmarks of the fully vector-based MNIST neural network indicate it's 10 times faster than the same network operating exclusively on scalars (in fact, we can benchmark both, side-by-side, using the same engine and a common toolbox or even construct the sum of the scalar-based and vector-based networks and train the amalgam together). Once we introduce matrix operations to `Delta`, I think we will land somewhere between 20 times faster (backprop library result; we use the same hmatrix bindings to C libraries to make the comparison meaningful) and 30 times faster (completely handwritten gradient). At the same time, we maintain competitive performance for scalars (the degradation on worst examples (prod) yet to be measured and perhaps mitigated) and once we get to matrices and gradients, they should be close to zero-cost when not used (e.g., when only vectors are used).

**Simon PJ**.  I'm very lost.   Your can write faster than I can read :-).

Here is what I understand.

* We already have an implementatation that works with vectors.  The purpose of this discussion is to make vectors more efficient.
* Question: what changes would we make to the paper ([final POPL version here](https://www.conference-publishing.com/download.php?Event=POPL22MAIN&Paper=989f5e99e7d2c5fac7101d06755364&Version=final)), to account for more-efficient vectors?

* Answer part 1.  Change the D[] translation on types, as shown in Section 8.3 of the paper, specifically
    ```
      D[Vector R] = Vector R * Vector Delta
      D[Vector A] = Vector D[A]     if A /= R
    ```
   That does not, by itself, imply a change in `Delta`, does it?

* Answer part 2.  For each operation on vectors we need to write their D versions.  E.g
  ```
  index_A = (Vector A * N) -> A
  ```
  (Remember we imagine having a type-indexed family of `index` operations, one for each type A.   So we have
  ```
  D[ index_R ] :: D[ (Vector R * N) -> R ]
               :: ((Vector R * Vector Delta) * N) -> M (R * Delta)
  ```
  So I guess we can define `D[index_R]` thus:
  ```
  D[index_R] ((arr, darr), i) = return (index arr i, index darr i)
  ```

* Answer part 3.  Now we have to do `build`.  We have
  ```
  D[ build_R ] :: D[ (N * (N -> R)) -> Vector R ]
               :: (N * (N -> M (R * Delta))) -> M (Vector R * Vector Delta)
  ```
  So I guess we define it like this
  ```
  D[ build_R ] (n, f)
    = ... hmm...
  ```
  We want to build two vectors *at once*, and do so monadically.
  Maybe we need a new primitive
  ```
  buildM2 :: (N * (N -> M (a,b))) -> M (Vector a, Vector b)
  ```

* Question: is that enough to improve efficiency?  I suspect not: we'll still generate a Delta
  with element-wise operations.  Maybe we need to add new primitives for dot-product, vector addition, etc, and use them instead of `build`?  Is `build` inherently inimical to efficiency here?  (Sad if so; going from one primitive to dozens is unattractive.)

Until these questions are settled, I cant' begin to understand the implementation details.
