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









----------------------------------

# Discussion area

Mikolaj says: We don't have any discussion feature as part of the wiki, so perhaps let's discuss here, mentioning who says what? If that's not a good fit, let's consider other methods at https://github.com/Mikolaj/mostly-harmless/discussions/15

