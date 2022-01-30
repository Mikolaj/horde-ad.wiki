Unfortunately, the `Delta` extension to matrices, as described below, was too simple and neither type-checked nor matched existing hmatrix operations. For a working version see [[Extending Delta to primitive Vector type]].


--

Let's venture to matrix operations to see which of the vector operations above are useful and if/how they can be generalized. Let me derive the derivative of operation

```Haskell
#> :: Matrix t -> Data.Vector.Storable.Vector t -> Data.Vector.Storable.Vector t
```

from

https://hackage.haskell.org/package/hmatrix-0.20.2/docs/Numeric-LinearAlgebra.html#v:-35--62-

because I know this operation is required for MNIST.

Let v be a vector and m be a matrix (v1, v2, v3). For now, I emulate this operation as

```Haskell
m #> v
== (v1, v2, v3) #> v
== deltaSeq (v1 <.> v, v2 <.> v, v3 <.> v)
```

Let's consider the second component of the dual number. 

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

So perhaps let's introduce 

```Haskell
DotL :: Matrix r -> Delta (Matrix r) -> Delta (Data.Vector.Storable.Vector r)
```

where `DotL l d` behaves similarly as

```Haskell
Seq (Dot l1 d1, Dot l2 d2, Dot l3 d3)
```

so that

```Haskell
derivative ((m, dm) #> (v, dv))
== Add (DotL (konst v) dm) (DotL m (Konst dv))
```

It's clear that `Dot` and `DotL` are the same algebraic operation once we generalize to arbitrary vector spaces. But in Haskell we need the explicit type conversion `Seq` and also we have two efficient concrete data types, `Data.Vector.Storable.Vector` and `hmatrix.Matrix`, that we can't just replace with lists of lists of scalars and be done. Similarly, a vector of vectors is not the same as a matrix and, especially, a vector of deltas of vectors is terribly more costly than a single delta of a matrix. We have no guarantees that matrices are close to square, so the vector of vectors representation may sometimes have O(n) elements instead of O(sqrt(n)), in which case, assuming that a program consists of a constant number of matrix (of size n) operations, a vector of deltas of vectors using `Dot` incurs O(n) space and time overhead, instead of O(1) for a delta of matrix using `DotL`).

Probably `Seq` should be generalized to matrices, too, but for MNIST this is not needed. Not sure about `Konst`.

What other matrix operations ML uses (e.g., any of the other fancy matrix products?)? Can we express their derivatives efficiently with the operations above? What algebraic structure is emerging from this exercise? Or should we not expect any?
