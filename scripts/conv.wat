;; 3x3 convolution over a 6x7 board stored cell by cell with a one-cell zero border
;; (rows of 9 cells). The number of channels must be a multiple of 16.
;; out[cell][o] = b[o] + sum over the 9 neighbours of w[o] . x[neighbour]
(module
  (import "e" "m" (memory 1))
  (func (export "conv") (param $x i32) (param $w i32) (param $b i32) (param $ch i32) (param $out i32)
    (local $r i32) (local $c i32) (local $o i32) (local $y i32) (local $i i32)
    (local $p i32) (local $q i32) (local $base i32) (local $dst i32) (local $row i32)
    (local $s0 v128) (local $s1 v128) (local $s2 v128) (local $s3 v128)
    (local.set $row (i32.mul (local.get $ch) (i32.const 12)))            ;; bytes in 3 cells
    (loop $R
      (local.set $c (i32.const 0))
      (loop $C
        ;; top-left neighbour, and the destination one row and one column further on
        (local.set $base (i32.add (local.get $x) (i32.mul (i32.shl (local.get $ch) (i32.const 2))
          (i32.add (i32.mul (local.get $r) (i32.const 9)) (local.get $c)))))
        (local.set $dst (i32.add (local.get $out) (i32.mul (i32.shl (local.get $ch) (i32.const 2))
          (i32.add (i32.mul (local.get $r) (i32.const 9)) (i32.add (local.get $c) (i32.const 10))))))
        (local.set $p (local.get $w))
        (local.set $o (i32.const 0))
        (loop $O
          (local.set $s0 (v128.const f32x4 0 0 0 0)) (local.set $s1 (v128.const f32x4 0 0 0 0))
          (local.set $s2 (v128.const f32x4 0 0 0 0)) (local.set $s3 (v128.const f32x4 0 0 0 0))
          (local.set $y (i32.const 0))
          (loop $Y
            (local.set $q (i32.add (local.get $base)
              (i32.mul (local.get $y) (i32.mul (local.get $ch) (i32.const 36)))))
            (local.set $i (local.get $row))
            (loop $I
              (local.set $s0 (f32x4.add (local.get $s0) (f32x4.mul (v128.load (local.get $p)) (v128.load (local.get $q)))))
              (local.set $s1 (f32x4.add (local.get $s1) (f32x4.mul (v128.load offset=16 (local.get $p)) (v128.load offset=16 (local.get $q)))))
              (local.set $s2 (f32x4.add (local.get $s2) (f32x4.mul (v128.load offset=32 (local.get $p)) (v128.load offset=32 (local.get $q)))))
              (local.set $s3 (f32x4.add (local.get $s3) (f32x4.mul (v128.load offset=48 (local.get $p)) (v128.load offset=48 (local.get $q)))))
              (local.set $p (i32.add (local.get $p) (i32.const 64)))
              (local.set $q (i32.add (local.get $q) (i32.const 64)))
              (br_if $I (local.tee $i (i32.sub (local.get $i) (i32.const 64)))))
            (br_if $Y (i32.lt_u (local.tee $y (i32.add (local.get $y) (i32.const 1))) (i32.const 3))))
          (local.set $s0 (f32x4.add (f32x4.add (local.get $s0) (local.get $s1)) (f32x4.add (local.get $s2) (local.get $s3))))
          (f32.store (i32.add (local.get $dst) (i32.shl (local.get $o) (i32.const 2)))
            (f32.add (f32.load (i32.add (local.get $b) (i32.shl (local.get $o) (i32.const 2))))
              (f32.add (f32.add (f32x4.extract_lane 0 (local.get $s0)) (f32x4.extract_lane 1 (local.get $s0)))
                       (f32.add (f32x4.extract_lane 2 (local.get $s0)) (f32x4.extract_lane 3 (local.get $s0))))))
          (br_if $O (i32.lt_u (local.tee $o (i32.add (local.get $o) (i32.const 1))) (local.get $ch))))
        (br_if $C (i32.lt_u (local.tee $c (i32.add (local.get $c) (i32.const 1))) (i32.const 7))))
      (br_if $R (i32.lt_u (local.tee $r (i32.add (local.get $r) (i32.const 1))) (i32.const 6))))))
