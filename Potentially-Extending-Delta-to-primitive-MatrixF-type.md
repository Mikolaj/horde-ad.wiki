This is moved from [[Extending Delta to primitive Vector type]] and partially outdated and superseded by new code and the discussion in the https://github.com/Mikolaj/horde-ad/issues/4 ticket. However, the informal derivation of `DotL` and `SeqL` is present only here.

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
