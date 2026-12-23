/-
Модель «трудоденег»: формальная верификация непротиворечивости на Lean 4.

Проверяемые инварианты (соответствуют Главе 4 диссертации):
  I1. Налог Харбергера неотрицателен и монотонен по самооценке.
  I2. Завышение самооценки строго увеличивает налог.
  I3. Чистый денежный трансфер сохраняет денежную массу.
  I4. Сжигание не увеличивает денежную массу.
  I5. Каппированные списания сохраняют неотрицательность балансов.
  I6. Арбитраж: штраф с нарушителя, награда присяжным, неотрицательный
      остаток сжигается (деньги не создаются из ничего).
  I7. Положительный налог без дохода ⇒ конечное банкротство завышающего агента.
  I8. Разнообразие покупателей (аналог QF) ограничено: 0 ≤ n ≤ n + k.
  I9. Коэффициент эмиссии η ограничен сверху единицей.
  I10. В замкнутом цикле (сговор) η не превосходит штрафного порога penalty.

Методологическое замечание: величины целочисленные (монеты дискретны), а
тактика omega (Presburger-арифметика) даёт полностью автоматическое
доказательство. Ставка налога α > 0 сведена к масштабу времени (α = 1 без
потери общности), поскольку все качественные утверждения от α не зависят.

Проверка:  lean model_consistency.lean
-/

-- =====================================================================
-- 1. Налог Харбергера на самооценку: Tax(P) = P (при α = 1)
-- =====================================================================

def harbergerTax (P : Int) : Int := P

theorem harbergerTax_nonneg (P : Int) (h : 0 ≤ P) : 0 ≤ harbergerTax P := by
  unfold harbergerTax
  omega

theorem harbergerTax_mono {P Q : Int} (h : P ≤ Q) : harbergerTax P ≤ harbergerTax Q := by
  unfold harbergerTax
  omega

-- Спекулянт/картель завышает цену на e > 0 ⇒ налог строго растёт.
theorem overprice_increases_tax {P e : Int} (he : 0 < e) :
    harbergerTax P < harbergerTax (P + e) := by
  unfold harbergerTax
  omega

-- =====================================================================
-- 2. Денежная масса: трансферы консервативны, сжигание убывает
-- =====================================================================

-- Покупатель платит V, продавец получает V. Сумма неизменна (чистый трансфер
-- не создаёт и не уничтожает деньги).
theorem transfer_conserves (a b V : Int) : a + b = (a - V) + (b + V) := by omega

-- Сжигание (налог/комиссия/штраф) не увеличивает денежную массу.
theorem burn_reduces_money (M V : Int) (hV : 0 ≤ V) : M - V ≤ M := by omega

-- Леджер-идентичность такта: M_{t+1} = M_t + emission - burn.
theorem money_update_identity (M emission burn : Int) :
    (M + emission) - burn = M + (emission - burn) := by omega

-- =====================================================================
-- 3. Неотрицательность балансов (все списания каппируются)
-- =====================================================================

theorem capped_deduction_nonneg (b x : Int) (hx : x ≤ b) : 0 ≤ b - x := by omega

-- =====================================================================
-- 4. Иммунный ответ сети (арбитраж / присяжные)
-- =====================================================================

-- Балансовая идентичность: нарушитель теряет штраф pen, присяжные получают
-- reward, остаток (pen - reward) сжигается.
theorem audit_penalty_conserves (bal pen reward : Int) :
    (bal - pen) + reward = bal - (pen - reward) := by omega

-- Сжигаемый арбитражем остаток неотрицателен, если награда не превосходит штраф.
theorem audit_burn_nonneg (pen reward : Int) (h : reward ≤ pen) : 0 ≤ pen - reward := by omega

-- =====================================================================
-- 5. Конечное банкротство завышающего агента без дохода
-- =====================================================================

-- Баланс — натуральное число; Nat-вычитание насыщается на нуле (списания
-- не могут увести баланс в минус).
def after : Nat → Nat → Nat → Nat
  | 0, b, _ => b
  | n + 1, b, tax => after n (b - tax) tax

-- Каждый шаг с положительным налогом либо строго уменьшает баланс,
-- либо баланс уже нулевой (банкротство).
theorem step_decreases_or_zero (b tax : Nat) (htax : 0 < tax) :
    b - tax < b ∨ b = 0 := by
  by_cases h : b < tax
  · by_cases hb : b = 0
    · right; exact hb
    · left; omega
  · left; omega

-- Положительный налог без дохода приводит к банкротству за конечное число
-- тактов (доказательство строгой индукцией по балансу).
theorem reaches_zero (tax : Nat) (htax : 0 < tax) (b : Nat) :
    ∃ n : Nat, after n b tax = 0 :=
  Nat.strongRecOn (motive := fun b => ∃ n : Nat, after n b tax = 0) b
    (fun b ih =>
      (by
        by_cases h : b < tax
        · exact ⟨1, by simp [after]; omega⟩
        · have hle : tax ≤ b := by omega
          have hlt : b - tax < b := Nat.sub_lt_self htax hle
          rcases ih (b - tax) hlt with ⟨n, hn⟩
          exact ⟨n + 1, hn⟩))

-- =====================================================================
-- 6. Эмиссия с защитой от сговора: ограниченность η
-- =====================================================================

-- Разнообразие покупателей (аналог Quadratic Funding): числитель n
-- не превосходит знаменатель n + k, т.е. diversity = n/(n+k) ∈ [0,1].
theorem qf_diversity_bounded (n k : Nat) : n ≤ n + k := by omega

-- Коэффициент полезной эмиссии — минимум независимости и разнообразия.
def eta (indep diversity : Int) : Int := if indep ≤ diversity then indep else diversity

theorem eta_nonneg (i d : Int) (hi : 0 ≤ i) (hd : 0 ≤ d) : 0 ≤ eta i d := by
  unfold eta
  split <;> omega

theorem eta_le_indep (i d : Int) : eta i d ≤ i := by
  unfold eta
  split <;> omega

-- η не превосходит 1, если оба фактора не превосходят 1.
theorem eta_bounded (i d : Int) (hi : i ≤ 1) (hd : d ≤ 1) : eta i d ≤ 1 := by
  unfold eta
  split <;> omega

-- В замкнутом цикле independence = penalty ⇒ эмиссия подавлена: η ≤ penalty.
theorem cycle_suppresses_emission (penalty d : Int) : eta penalty d ≤ penalty := by
  unfold eta
  split <;> omega
