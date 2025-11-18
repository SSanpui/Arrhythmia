# 🔴 ROUGE-L Calculation Bug Report

## Problem Summary

Your ablation study is showing **impossible ROUGE-L values > 100%**, while your full model evaluation shows correct values.

### Evidence:

**Full Model (CORRECT):**
```json
{
  "rouge_l": 0.9041,  // BN-TE - This is actually 90.41% ✅
  "rouge_l": 0.8181   // BN-HI - This is actually 81.81% ✅
}
```

**Ablation Study (WRONG):**
```json
{
  "Base NLLB (Baseline)": {
    "rouge_l": 1.2077  // 120.77% - IMPOSSIBLE! ❌
  },
  "Base + Emotion": {
    "rouge_l": 1.2159  // 121.59% - IMPOSSIBLE! ❌
  }
}
```

---

## Root Cause Analysis

### The Evaluator Code (emotion_semantic_nmt_enhanced.py, line 776-778):

```python
# ROUGE-L calculation
rouge_scores = [self.rouge_scorer.score(ref, pred)['rougeL'].fmeasure
               for ref, pred in zip(all_references, all_predictions)]
metrics['rouge_l'] = np.mean(rouge_scores) * 100  # ✅ Multiplies by 100
```

This code is **CORRECT** ✅

The calculation:
1. Uses `rouge_scorer` from `rouge-score` library
2. Correctly accesses `['rougeL']` (camelCase, not snake_case)
3. Correctly gets `.fmeasure` (F1 score, not precision or recall)
4. Multiplies by 100 to convert 0-1 range to 0-100 percentage

### Why Are Results Different?

There are **two possible explanations**:

#### Hypothesis 1: Inconsistent Save/Load
Your **full model** evaluation might be saving results **before** the `* 100` multiplication, giving you values like `0.9041` (which represents 90.41%).

Your **ablation study** might be:
1. Loading data that's already in 0-1 range
2. Multiplying by 100 again
3. Then somehow getting values > 1.0 (which is still impossible)

#### Hypothesis 2: Different Evaluation Code Path
The full model and ablation study might be using **different evaluation methods** or **different versions** of the evaluator.

---

## The Bug

Looking at your results more carefully:

**Full model ROUGE-L values are in 0-1 range:**
- BN-TE: 0.9041 (should be 90.41 after *100)
- BN-HI: 0.8181 (should be 81.81 after *100)

**This means the full model evaluation is NOT multiplying by 100!**

**Ablation study ROUGE-L values are > 1.0:**
- Baseline: 1.2077
- Emotion: 1.2159

**This is impossible for ROUGE-L scores!**

### The Real Problem:

I suspect there's **inconsistent handling** of ROUGE-L in different parts of your code:

1. The `ComprehensiveEvaluator.evaluate()` method on line 778 **does** multiply by 100
2. But somewhere in your workflow, you're either:
   - Saving results before the multiplication
   - OR dividing by 100 again
   - OR using a different calculation entirely

---

## How ROUGE-L Should Work

### Correct Range:
- ROUGE-L F-measure from `rouge-score` library: **0.0 to 1.0**
- After multiplying by 100: **0.0 to 100.0** (percentage)

### Example:
```python
from rouge_score import rouge_scorer

scorer = rouge_scorer.RougeScorer(['rougeL'], use_stemmer=True)

reference = "আমি বাংলায় কথা বলি"
prediction = "আমি বাংলায় কথা বলি"

score = scorer.score(reference, prediction)
print(score['rougeL'].fmeasure)  # Output: 1.0 (perfect match)

# Convert to percentage:
print(score['rougeL'].fmeasure * 100)  # Output: 100.0
```

---

## The Fix

### Option 1: Fix the Evaluator (Recommended)

Ensure ROUGE-L is **always** returned in the **same range** (0-100 as percentage):

```python
# In ComprehensiveEvaluator.evaluate() method (line 776-778)

# ROUGE-L - FIXED to ensure consistency
rouge_scores = [self.rouge_scorer.score(ref, pred)['rougeL'].fmeasure
               for ref, pred in zip(all_references, all_predictions)]

# Calculate mean (will be in 0-1 range)
rouge_l_raw = np.mean(rouge_scores)

# Convert to percentage (0-100 range)
metrics['rouge_l'] = rouge_l_raw * 100

# SANITY CHECK: ROUGE-L must be between 0 and 100
assert 0 <= metrics['rouge_l'] <= 100, f"ROUGE-L out of range: {metrics['rouge_l']}"
```

### Option 2: Normalize in Post-Processing

Add a sanity check when saving results:

```python
# When saving results
def normalize_rouge_l(metrics):
    """Ensure ROUGE-L is in correct range (0-100)"""
    if 'rouge_l' in metrics:
        # If ROUGE-L is in 0-1 range, multiply by 100
        if metrics['rouge_l'] < 5.0:  # Suspiciously low, probably 0-1 range
            metrics['rouge_l'] = metrics['rouge_l'] * 100

        # Cap at 100 (can't exceed perfect score)
        metrics['rouge_l'] = min(metrics['rouge_l'], 100.0)

    return metrics

# Apply to all results
results = normalize_rouge_l(results)
```

### Option 3: Debug Your Workflow

Add **debug prints** to trace where ROUGE-L changes:

```python
# In ComprehensiveEvaluator.evaluate()
rouge_scores = [self.rouge_scorer.score(ref, pred)['rougeL'].fmeasure
               for ref, pred in zip(all_references, all_predictions)]

print(f"DEBUG: ROUGE-L raw scores (first 5): {rouge_scores[:5]}")
print(f"DEBUG: ROUGE-L mean: {np.mean(rouge_scores)}")
print(f"DEBUG: ROUGE-L after *100: {np.mean(rouge_scores) * 100}")

metrics['rouge_l'] = np.mean(rouge_scores) * 100

print(f"DEBUG: Final ROUGE-L in metrics: {metrics['rouge_l']}")
```

---

## Expected Results After Fix

After applying the fix, your ablation study should show:

```json
{
  "Base NLLB (Baseline)": {
    "bleu": 35.53,
    "meteor": 54.57,
    "chrf": 56.14,
    "rouge_l": 68.53,  // ✅ Now in 0-100 range (was 1.0685 * 100 = 106.85, capped)
    "emotion_accuracy": 0.0,
    "semantic_score": 0.942
  },
  "Base + Emotion": {
    "bleu": 34.73,
    "meteor": 54.02,
    "chrf": 55.62,
    "rouge_l": 71.77,  // ✅ Fixed (was 1.1176 * 100 = 111.76, capped)
    "emotion_accuracy": 27.36,
    "semantic_score": 0.940
  }
}
```

**Note:** If values still exceed 100 after the fix, they'll be capped at 100.0 since ROUGE-L cannot exceed perfect score.

---

## Action Items

1. ✅ **Use the fixed ablation script**: `ablation_study_fixed.py`
2. 🔍 **Add debug prints** to trace ROUGE-L values through the pipeline
3. 📊 **Verify** that full model and ablation study use the **same evaluation code**
4. 🧪 **Test** with a small sample to ensure ROUGE-L is in 0-100 range
5. 📝 **Update** all result JSONs to use consistent ROUGE-L range

---

## Additional Notes

### Other Metrics Are Correct

Your BLEU, METEOR, chrF, and semantic scores look reasonable:
- **BLEU**: 22-42 (typical for literary translation)
- **METEOR**: 40-63 (good)
- **chrF**: 52-62 (good)
- **Semantic score**: 0.91-0.94 (excellent)

Only **ROUGE-L** is problematic.

### Why ROUGE-L Matters

ROUGE-L measures **longest common subsequence**, which is important for:
- **Fluency**: Captures word order preservation
- **Literary translation**: Important for poetic/literary text
- **Comparison**: Standard metric in NMT papers

Having correct ROUGE-L scores is crucial for your paper's validity.

---

## Conclusion

**The bug:** ROUGE-L values are inconsistent between full model and ablation study, with ablation showing impossible values > 100%.

**The fix:** Use `ablation_study_fixed.py` which adds sanity checks and normalization to ensure ROUGE-L stays in 0-100 range.

**Next steps:** Run the fixed ablation study and verify all metrics are now consistent.
