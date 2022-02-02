Let's edit this document here, but discuss at https://github.com/Mikolaj/horde-ad/issues/4. The branch with a corresponding code is https://github.com/Mikolaj/horde-ad/tree/delta-vector/src/HordeAd

--

We agreed to move one step at a time: step 1 is: introduce 1-d vectors only.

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

Soon (using 8.3) [**Mikolaj says**: the below was an amazing hint to get me going, but could we make precise what "using 8.3" means, etc.? Or is it just a part of brainstorming and discussion and can be moved to and continued in the ticket?]

```
(xv, dxv) + (yv, dyv) = (xv + xy, dxv + dyv)
(xv, dxv) . (yv, dyv) = (xv . yv, dxv . yv + xv . dyv)


eval x (Dot vec u) = evalV (x * vec) u

evalV :: Vector R -> Vector Delta -> ...
```

I needed to add two more constructor to `Delta`:

```Haskell
  Konst :: Delta r -> Delta (Data.Vector.Storable.Vector r)
  Seq :: Data.Vector.Vector (Delta r) -> Delta (Data.Vector.Storable.Vector r)
```

See the discussion in the ticket and code. `Konst` can be defined in terms of `Seq`, so if benchmarks prove this does not degrade performance, only `Seq` is going to stay. At some point I will try here to derive whatever needs deriving for `Seq` and the operation that uses it, in a semi-formal way. Ideas for a better operation than `Seq` are welcome. The context in which it's used in MNIST is performing many dot product operations on a lot of `Delta (Data.Vector.Storable.Vector r)` vectors, thus obtaining `Data.Vector.Vector (Delta r)` vector of their results and then applying `Seq` to be able to return from the scalar-delta level to the vector-delta level and continue the operations (basically, we hack around the lack of a particular matrix-delta operation returning a vector-delta). An illustration of an analogous situation for matrices is at [[Potentially Extending Delta to primitive MatrixF type]].