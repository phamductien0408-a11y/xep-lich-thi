/-!
# Hoán đổi Kempe giữ tính hợp lệ của phép tô màu

Phần 1 chứng minh định lý cho đồ thị bất kỳ: đổi hai màu `a`, `b` trên một tập đóng kín theo
các cạnh nối hai màu này không làm phát sinh xung đột.

Phần 2 cài đặt thuật toán dựng chuỗi Kempe trên `Fin n`, chứng minh thuật toán dừng, trả về
đúng tập các đỉnh tới được, và do đó hàm `kempe` luôn biến phép tô hợp lệ thành phép tô hợp lệ.
-/

namespace ExamTT

/-! ## Phần 1. Định lý tổng quát -/

/-- Phép tô `c` hợp lệ khi hai đỉnh kề nhau luôn khác màu. -/
def Proper {V : Type} (adj : V → V → Prop) (c : V → Nat) : Prop :=
  ∀ u v, adj u v → c u ≠ c v

/-- Đổi chỗ hai màu `a` và `b`, giữ nguyên mọi màu khác. -/
def swapColor (a b x : Nat) : Nat :=
  if x = a then b else if x = b then a else x

/-- Áp dụng `swapColor` cho các đỉnh thuộc `K`. -/
def kempeSwap {V : Type} (K : V → Bool) (c : V → Nat) (a b : Nat) (v : V) : Nat :=
  if K v then swapColor a b (c v) else c v

/-- `K` đóng: láng giềng mang màu `a` hoặc `b` của một đỉnh thuộc `K` cũng thuộc `K`. -/
def Closed {V : Type} (adj : V → V → Prop) (c : V → Nat) (a b : Nat) (K : V → Bool) : Prop :=
  ∀ u v, K u = true → adj u v → (c v = a ∨ c v = b) → K v = true

theorem swapColor_involutive (a b x : Nat) : swapColor a b (swapColor a b x) = x := by
  unfold swapColor
  grind

theorem swapColor_injective {a b x y : Nat} (h : swapColor a b x = swapColor a b y) : x = y := by
  rw [← swapColor_involutive a b x, h, swapColor_involutive]

/-- Đỉnh ngoài `K` kề với đỉnh trong `K` không thể trùng màu sau khi hoán đổi. -/
theorem swapColor_ne_of_outside {a b x y : Nat} (hxy : x ≠ y) (hy : ¬(y = a ∨ y = b)) :
    swapColor a b x ≠ y := by
  unfold swapColor
  grind

/-- **Định lý 4.7.** Hoán đổi hai màu trên một tập đóng giữ tính hợp lệ. -/
theorem kempeSwap_proper {V : Type} {adj : V → V → Prop} (symm : ∀ u v, adj u v → adj v u)
    {c : V → Nat} (hc : Proper adj c) {a b : Nat} {K : V → Bool} (hK : Closed adj c a b K) :
    Proper adj (kempeSwap K c a b) := by
  intro u v huv
  have hne := hc u v huv
  unfold kempeSwap
  cases hu : K u <;> cases hv : K v
  · simpa using hne
  · have hout : ¬(c u = a ∨ c u = b) := fun h => by
      simp [hK v u hv (symm u v huv) h] at hu
    simpa using (swapColor_ne_of_outside (Ne.symm hne) hout).symm
  · have hout : ¬(c v = a ∨ c v = b) := fun h => by
      simp [hK u v hu huv h] at hv
    simpa using swapColor_ne_of_outside hne hout
  · simpa using fun h => hne (swapColor_injective h)

/-- Hoán đổi hai lần trên cùng một tập trả lại phép tô ban đầu. -/
theorem kempeSwap_involutive {V : Type} (K : V → Bool) (c : V → Nat) (a b : Nat) :
    kempeSwap K (kempeSwap K c a b) a b = c := by
  funext v
  unfold kempeSwap
  cases K v <;> simp [swapColor_involutive]

/-! ## Phần 2. Thuật toán dựng chuỗi trên `Fin n` -/

section Algorithm

variable {n : Nat}

/-- Đỉnh ngoài `K` mang màu `a` hoặc `b` và kề với một đỉnh thuộc `K`, nếu có. -/
def frontier (adj : Fin n → Fin n → Bool) (c : Fin n → Nat) (a b : Nat) (K : Fin n → Bool) :
    Option (Fin n) :=
  (List.finRange n).find? fun v =>
    !K v && (c v == a || c v == b) && (List.finRange n).any fun u => K u && adj u v

def add (K : Fin n → Bool) (v : Fin n) : Fin n → Bool := fun w => K w || w == v

/-- Số đỉnh chưa thuộc `K`, dùng làm độ đo giảm nghiêm ngặt. -/
def missing (K : Fin n → Bool) : Nat := (List.finRange n).countP fun v => !K v

theorem countP_lt_of_witness {α : Type} {p q : α → Bool} {x : α} :
    ∀ {l : List α}, (∀ y, q y = true → p y = true) → x ∈ l → p x = true → q x = false →
      l.countP q < l.countP p
  | [], _, hx, _, _ => by simp at hx
  | y :: l, hqp, hx, hp, hq => by
    have hle : l.countP q ≤ l.countP p := List.countP_mono_left fun z _ => hqp z
    rcases List.mem_cons.mp hx with rfl | hx
    · simp only [List.countP_cons, hp, hq]
      simp
      omega
    · have ih := countP_lt_of_witness hqp hx hp hq
      have := hqp y
      simp only [List.countP_cons]
      cases hy : q y <;> cases hy' : p y <;> simp_all <;> omega

theorem missing_add_lt {K : Fin n → Bool} {v : Fin n} (hv : K v = false) :
    missing (add K v) < missing K := by
  refine countP_lt_of_witness (x := v) ?_ (List.mem_finRange v) ?_ ?_
  · intro w
    simp only [add]
    cases K w <;> simp
  · simp [hv]
  · simp [add]

theorem frontier_some {adj : Fin n → Fin n → Bool} {c : Fin n → Nat} {a b : Nat}
    {K : Fin n → Bool} {v : Fin n} (h : frontier adj c a b K = some v) :
    K v = false ∧ (c v = a ∨ c v = b) ∧ ∃ u, K u = true ∧ adj u v = true := by
  have := List.find?_some h
  simpa [and_assoc] using this

set_option linter.unusedVariables false in
/-- Thêm dần các đỉnh biên cho tới khi tập đóng kín. -/
def grow (adj : Fin n → Fin n → Bool) (c : Fin n → Nat) (a b : Nat) (K : Fin n → Bool) :
    Fin n → Bool :=
  match h : frontier adj c a b K with
  | none => K
  | some v => grow adj c a b (add K v)
termination_by missing K
decreasing_by exact missing_add_lt (frontier_some h).1

/-- Tập đỉnh tới được từ `K` qua các cạnh dẫn tới đỉnh mang màu `a` hoặc `b`. -/
inductive Reach (adj : Fin n → Fin n → Bool) (c : Fin n → Nat) (a b : Nat) (K : Fin n → Bool) :
    Fin n → Prop
  | base {v} : K v = true → Reach adj c a b K v
  | step {u v} : Reach adj c a b K u → adj u v = true → (c v = a ∨ c v = b) → Reach adj c a b K v

variable {adj : Fin n → Fin n → Bool} {c : Fin n → Nat} {a b : Nat}

theorem closed_of_frontier_none {K : Fin n → Bool} (h : frontier adj c a b K = none) :
    Closed (fun u v => adj u v = true) c a b K := by
  intro u v hu huv hcol
  cases hv : K v
  · have := List.find?_eq_none.mp h v (List.mem_finRange v)
    simp [hv, hcol] at this
    simp [this u hu] at huv
  · rfl

theorem grow_closed (K : Fin n → Bool) :
    Closed (fun u v => adj u v = true) c a b (grow adj c a b K) := by
  fun_induction grow adj c a b K with
  | case1 K h => exact closed_of_frontier_none h
  | case2 K v _ ih => exact ih

theorem subset_grow (K : Fin n → Bool) : ∀ v, K v = true → grow adj c a b K v = true := by
  fun_induction grow adj c a b K with
  | case1 K _ => exact fun _ hv => hv
  | case2 K v _ ih => exact fun w hw => ih w (by simp [add, hw])

/-- Thêm một đỉnh đã tới được không làm tập tới được lớn hơn. -/
theorem reach_of_reach_add {K : Fin n → Bool} {v : Fin n} (hv : Reach adj c a b K v) {w : Fin n}
    (hw : Reach adj c a b (add K v) w) : Reach adj c a b K w := by
  induction hw with
  | base hx =>
    simp only [add, Bool.or_eq_true, beq_iff_eq] at hx
    rcases hx with hx | rfl
    · exact .base hx
    · exact hv
  | step _ hadj hcol ih => exact .step ih hadj hcol

theorem grow_sound (K : Fin n → Bool) :
    ∀ v, grow adj c a b K v = true → Reach adj c a b K v := by
  fun_induction grow adj c a b K with
  | case1 K _ => exact fun _ hv => .base hv
  | case2 K v h ih =>
    obtain ⟨_, hcol, u, hu, huv⟩ := frontier_some h
    exact fun w hw => reach_of_reach_add (.step (.base hu) huv hcol) (ih w hw)

/-- `grow` trả về đúng tập các đỉnh tới được. -/
theorem grow_iff (K : Fin n → Bool) (v : Fin n) :
    grow adj c a b K v = true ↔ Reach adj c a b K v := by
  constructor
  · exact grow_sound K v
  · intro h
    induction h with
    | base hv => exact subset_grow K _ hv
    | step _ hadj hcol ih => exact grow_closed K _ _ ih hadj hcol

/-- Chuỗi Kempe chứa `v` đối với màu của `v` và màu `b`. -/
def chain (adj : Fin n → Fin n → Bool) (c : Fin n → Nat) (v : Fin n) (b : Nat) : Fin n → Bool :=
  grow adj c (c v) b fun w => w == v

/-- Chuyển đỉnh `v` sang màu `b` bằng cách hoán đổi trọn chuỗi Kempe của nó. -/
def kempe (adj : Fin n → Fin n → Bool) (c : Fin n → Nat) (v : Fin n) (b : Nat) : Fin n → Nat :=
  kempeSwap (chain adj c v b) c (c v) b

/-- **Định lý 4.8.** Hàm `kempe` biến phép tô hợp lệ thành phép tô hợp lệ. -/
theorem kempe_proper (symm : ∀ u v, adj u v = true → adj v u = true)
    (hc : Proper (fun u v => adj u v = true) c) (v : Fin n) (b : Nat) :
    Proper (fun u v => adj u v = true) (kempe adj c v b) :=
  kempeSwap_proper symm hc (grow_closed _)

/-- Sau phép biến đổi, đỉnh `v` mang đúng màu yêu cầu. -/
theorem kempe_apply_self (v : Fin n) (b : Nat) : kempe adj c v b v = b := by
  have h : chain adj c v b v = true := subset_grow _ v (by simp)
  simp [kempe, kempeSwap, h, swapColor]

end Algorithm

/-! Ví dụ chạy được: đường đi 0-1-2-3 tô màu 0, 1, 0, 2; chuyển đỉnh 0 sang màu 1. -/

def path4 (u v : Fin 4) : Bool := u.val + 1 == v.val || v.val + 1 == u.val

#guard (List.finRange 4).map (kempe path4 (fun v => [0, 1, 0, 2][v]) 0 1) = [1, 0, 1, 2]

end ExamTT
