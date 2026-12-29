# DOVE → Chest X-ray: Phase 2 (v2) — Text side with BioWordVec, IGA, and ROAM

**Version 2. This replaces the earlier GloVe-based Phase 2 spec entirely.** Changes from v1:
- word embeddings are BioWordVec (200-d), not GloVe (300-d);
- IGA and ROAM get full, separately verified implementations;
- the loss (Eq. 30–31) moves to Phase 3 together with training.

Paper: DOVE (Ma, Pan, Bai, IEEE TGRS 2024), `docs/dove_paper.pdf`. Read Sec. III-A(2), III-B, III-C, III-D (Eq. 29 only)
and Fig. 2, 3, 4 before coding. No official code exists. Where the paper is silent, use the default given here and
log it in `docs/design_decisions.md` under a "Phase 2" heading.

**Ground rules**
- Phase 1 files (`dove_cxr/models/msv_encoder.py`, `roi_encoder.py`, `visual_unit.py`) must not be modified. Import and reuse them. All existing tests keep passing. Hash-check these files at the end of every step.
- Visual inputs come from the frozen-feature cache (`data/cache/frozen_v1/`).
- **Privacy:** no report text, token lists, vocabulary words or patient/study/dicom IDs in `docs/` or any committed file. Aggregates only. Verbatim material goes under the git-ignored `data/` or `outputs/`. Run `scripts/privacy_scan.py` before every commit.
- Every line that implements an equation carries `# Eq. (n): <formula>  shape: ...`.
- No loss function from the paper and no training loop in Phase 2. Tests that need a scalar use a dummy loss.

**Three steps. Stop and report after each one.**
- **2A** — §2, text pipeline and BioWordVec.
- **2B** — §3–6: text encoder, gated attention, DTGA, IGA.
- **2C** — §7–9: ROAM, the full forward model, the pair dataset, smoke test.

---

## 1. Notation (additions to Phase 1)

| Symbol | Meaning | Value |
|---|---|---|
| N_c | true token count of a text | ≤ L_max |
| L_max | max tokens per text | **160** (≈ p99 of findings+impression, from `docs/text_report.md`) |
| V | vocab size including `<pad>`=0 and `<unk>`=1 | from §2.4 (expect ≈ 5,051) |
| d_w | word-embedding size | **200** (BioWordVec; the paper's 300 was GloVe's size, see §2.6) |
| d | shared embedding size = GRU hidden size per direction | **512** |
| h | gated self-attention heads | **2** (Sec. IV-B, "2 headers") |
| B_i, B_t | number of images / texts in a batch | B_i = B_t = 100 in training (Phase 3) |

---

## 2. Step 2A — text pipeline and BioWordVec (`dove_cxr/text/`)

### 2.1 Text construction
- Text = findings + " " + impression, in natural order. If one section is empty, use the other.
- Use the original `findings` / `impression` columns only, **never `text_augment`**.
- Rationale: duplicate texts drop from 25–33% (impression alone) to 3.4–6.1% (both sections).

### 2.2 Tokenizer
- Lowercase, then `re.findall(r"[a-z0-9]+", text)`. This drops punctuation, the `___` placeholders and separator lines.
- It must be the same shared function `scripts/measure_report_text.py` uses. A test checks that counts reproduce `docs/text_report.md`.
- Note: BioWordVec itself was trained on NLTK-tokenized, lowercased text. Our tokenizer differs only on punctuation and hyphen handling; the coverage numbers in §2.6 will show whether that matters.

### 2.3 Truncation (protect the impression)
- If findings + impression exceed L_max:
  - keep the impression fully, truncating it only if it alone exceeds L_max;
  - cut the findings from the end to fill the remaining budget;
  - output = findings_truncated + impression.
- Record `truncated: bool` per pair, and report the truncated fraction per split.

### 2.4 Vocabulary
- Built from the train split only, all train rows. min_count = 5.
- Index 0 = `<pad>`, 1 = `<unk>`, then tokens by descending count, ties alphabetical.
- Saved to `data/text/vocab.json` (git-ignored). OOV tokens map to `<unk>`.

### 2.5 Token cache
- `data/text/tokens_v1.parquet` with `report_key, dicom_id, ids, length, truncated`.
- `data/text/manifest.json` with the tokenizer source hash, L_max, min_count, vocab hash and index hash.
- Loading refuses a mismatch, the same pattern as the feature cache.

### 2.6 BioWordVec initialization
- **File:** `BioWordVec_PubMed_MIMICIII_d200.vec.bin`, ≈13 GB, word2vec **binary** format: 200-d, lowercased, about 16.5M words, trained on PubMed + MIMIC-III clinical notes. Get the exact download link from the official README at https://github.com/ncbi-nlp/BioSentVec (NCBI FTP).
- **Disk:** check free disk space before downloading; proceed only if free space − 13 GB > 50 GB. Record the file's sha256.
- **RAM:** do **not** load the whole file with gensim, which needs about 13 GB of RAM. Write a **streaming reader** for the word2vec binary format:
  - a header line `vocab_size dim`;
  - then, per entry, the word bytes up to a space, followed by `dim` float32 values;
  - keep only the words in our vocab.
- Validate the reader on the first 1,000 entries against `gensim.models.KeyedVectors.load_word2vec_format(..., binary=True, limit=1000)`. They must be bitwise equal.
- **Coverage over the vocab, excluding specials:**
  - type coverage = % of vocab words found;
  - token-weighted coverage = % of train token occurrences whose word is found.
  - Aggregates go to `docs/text_report.md` under "BioWordVec coverage". The top-50 missing words go to `outputs/` (ignored).
- **If token-weighted coverage < 99.0%: stop and report.** Do not download the 26 GB fastText model; I will decide. That model can produce vectors for OOV words from subwords, but needs a lot of RAM.
- **`data/text/emb_init.npy`** (V × 200, float32):
  - found words = their BioWordVec vectors;
  - `<pad>` = zeros;
  - `<unk>` and not-found words = N(0, σ²), where σ = std of the selected BioWordVec vectors, seed 42.
- **Dimension decision, to log:** d_w = 200, with **no** extra 200→300 projection. The paper's 300 is simply GloVe's native size, the same reasoning as the 1024-d RGRG features in Phase 1. The GRU's input weights (Eq. 3–4) already map d_w to d, and a linear 200→300 layer in front of them would add no expressive power.
- **Leakage note, to log:** BioWordVec saw MIMIC-III notes from the same hospital (BIDMC, 2001–2012), while MIMIC-CXR covers 2011–2016. Word embeddings carry no image–report pairing, so this is not retrieval leakage. It's domain-matched pretraining.
- Once `emb_init.npy` is built and verified, the 13 GB file may be deleted. Keep its sha256 and download URL in the manifest, so it can be reproduced.

**Stop after 2A.** Report:
- truncated fraction per split;
- V;
- type and token-weighted coverage;
- the sha256 of the BioWordVec file;
- disk and RAM used;
- reader-validation result.

---

## 3. Text encoder, Eq. (3)–(4) — `dove_cxr/models/text_encoder.py` (Step 2B)

```
e_i   = W_e w_i                      nn.Embedding(V, 200, padding_idx=0), init from emb_init.npy
h^f_i = GRU^f(e_i, h^f_{i-1})        Eq. (3)   H^f = [h^f_1 .. h^f_Nc]^T ∈ R^{Nc×d}
h^b_i = GRU^b(e_i, h^b_{i+1})        Eq. (4)   H^b = [h^b_1 .. h^b_Nc]^T ∈ R^{Nc×d}
```
- **Embedding:** trainable by default; flag `freeze_word_emb=False`. [UNSPECIFIED. Fig. 2 marks only the RoI encoder, and Sec. IV-B only the ResNet, as frozen.]
- **GRU:** `nn.GRU(200, d, num_layers=1, batch_first=True, bidirectional=True)`. [Layer count unspecified → 1.]
- **Packing is mandatory:** `pack_padded_sequence(..., enforce_sorted=False)` with the true lengths. Otherwise the backward GRU of Eq. (4) would start on padding instead of each text's last real token.
- **Outputs:** H^f = out[..., :d] and H^b = out[..., d:], each B_t × N_c × d, zero beyond each length. Also `lengths` and a boolean `token_mask`.

## 4. Gated Self-Attention G(·), Eq. (6)–(11) — `dove_cxr/models/gated_attention.py`

Input X ∈ R^{B×N×d} plus `token_mask`.
```
Eq.(7)   Q = X W_Q + b_Q ;  K = X W_K + b_K ;  V = X W_V + b_V        Linear(d,d) each
Eq.(8)   G = σ( (Q ⊙ K) W_A + b_A )                                  ⊙ element-wise, σ sigmoid, W_A Linear(d,d)
Eq.(9)   Q' = G ⊙ Q
Eq.(10)  K' = G ⊙ K
Eq.(11)  X̃ = Softmax( Q' K'^T / √d_h ) V                            row-wise softmax over keys
```
- **Heads:** Eq. (7)–(10) run at full width d, exactly as written. Q', K' and V are then split along features into h = 2 heads of d_h = 256. Eq. (11) is applied per head and the heads are concatenated back to d.
  - **No output projection,** because Eq. (11) has none.
  - [DECISION: the paper writes √d for the single-formula case; per head we scale by √d_h. Log it.]
- **Masking:** padded keys get −inf before the softmax. Outputs at padded query positions are ignored downstream, since they're excluded from every mean.

## 5. DTGA, Eq. (12)–(16) — `dove_cxr/models/dtga.py` (Fig. 3)

One GA instance and one F instance per direction. Each G(·) output is computed once and reused by both of its consumers.
```
Eq.(12)  H̃^f = G_f(H^f)                       symmetric: H̃^b = G_b(H^b)
Eq.(13)  T_f = H̃^f + H^f                      symmetric: T_b = H̃^b + H^b
Eq.(14)  P^b = F_b(H̃^b)    [= F(G(H^b))]      symmetric: P^f = F_f(H̃^f)
Eq.(15)  T_f⊙b = T_f ⊙ P^b                    symmetric: T_b⊙f = T_b ⊙ P^f
         T_c = T_f⊙b + T_b⊙f
Eq.(16)  F_G = MLP(T_c) + T_c                  F_G ∈ R^{B_t×N_c×d}
```
- **F(·)** = Linear(d,d) → ReLU → Linear(d,d) → **Sigmoid**. [UNSPECIFIED. The paper says "2-layer fully connected" and calls P^b a "probability matrix".]
- **MLP in Eq. (16)** = Linear(d,d) → ReLU → Linear(d,d).
- **Sharing:** one G per direction, reused. [DECISION: the paper calls DTGA "lightweight" with "less attention operations".]
- **Ablation flag** `dtga_inputs ∈ {"fb" (default), "ff", "bb", "avg"}`, matching Table II's input combinations.

## 6. IGA — Inter-modal Guidance Attention, Eq. (23)–(28) — `dove_cxr/models/iga.py` (Fig. 4b)

IGA has six stages. Each maps to an equation. Implement them **literally**: expand, then bmm, with no algebraic shortcuts.

| Stage | Equation | Operation | Shape |
|---|---|---|---|
| 1. Global average pooling (pre-process) | Eq. (23) | E_R = (1/N_r) Σ_i r_i over the 36 rows of F_R; E_G = (1/N_c) Σ_i g_i over each text's **real** tokens of F_G (masked mean) | E_R: B_i×d, E_G: B_t×d |
| 2. Expansion (pre-process) | Sec. III-C(2) | for image i: E'_R(i) = E_R[i] repeated B_t times; E'_G = the B_t texts' E_G stacked | B_t×d each |
| 3. Linear projections | Eq. (24), (25) | F'_R(i) = E'_R(i) W_R^iga + b_R^iga ;  F'_G = E'_G W_G + b_G | B_t×d |
| 4. Cross-modality attention scoring | Eq. (26) | S_RG(i) = σ( F'_R(i) F'_G^T ), sigmoid, **no** scaling, as written | B_t×B_t |
| 5. Guided enrichment + residual | Eq. (27) | F_R⊕G(i) = S_RG(i) F'_G + F'_G | B_t×d |
| 6. Nonlinear head (MLP + residual) | Eq. (28) | F_RG(i) = MLP(F_R⊕G(i)) + F_R⊕G(i) | B_t×d |

- **Output:** T_RG ∈ R^{B_i×B_t×d}, where T_RG[i, j] = F_RG(i)[j] is text j's final embedding when guided by image i.
- **E_R is the same quantity as Phase 1's V_R** (the mean of F_R's 36 rows). Compute it from the F_R that is passed in. A test asserts equality with `visual_unit`'s V_R.
- **E_G is the same quantity as T_G** (Eq. 29 applied to F_G). One masked-mean function is used for both.
- **W_R^iga, b_R^iga are new parameters,** distinct from IFA's W_R of Eq. (18), even though the paper reuses the symbol. Name them `iga.lin_R` / `iga.lin_G`.
- **MLP (Eq. 28)** = Linear(d,d) → ReLU → Linear(d,d). This is the "Nonlinear Head" of Fig. 4b, and Table IV's best configuration (IGA = N). There is exactly one MLP plus one residual here. **Do not add any other layer.** The "nonlinear transformation" and the "final MLP" are the same operation, Eq. (28).
- **IGA updates only the text side.** E_R guides but is not itself modified. Eq. (27) adds F'_G, not F'_R.
- **Why T_RG is not averaged over its B_t rows:** Sec. III-D says T_RG is obtained "similarly" by averaging. But averaging F_RG(i) over its rows would merge all B_t texts into one vector per image and make retrieval impossible. Each row is one text. Log this interpretation (I1) and the alternative pairwise reading.
- **Optional `image_chunk` argument:** loops over chunks of images, for memory at evaluation time. It must not change any value.
- **Property to test and log:** every row of F'_R(i) is identical, so every row of S_RG(i) is identical. Hence F_R⊕G(i)[j] = c_i + F'_G[j], with c_i = Σ_k σ(F'_R(i)·F'_G[k]) F'_G[k]. In words: image i guides each text by adding one image-specific context vector, built from **all** texts in the batch. So T_RG depends on which texts share the batch, and Phase 3 must fix the evaluation text-batching protocol.

**Stop after 2B.** Report the test output (§9 items 1–8), the per-module parameter counts, and the Phase 2 design-log entries so far.

---

## 7. ROAM — Regional-Oriented Attention Module (Sec. III-C, Fig. 2, Fig. 4) — `dove_cxr/models/roam.py` (Step 2C)

ROAM = IFA (Part 1, intra-modal fusion; built in Phase 1) + IGA (Part 2, inter-modal guidance; §6). Both are oriented by the **same** regional features F_R.

```
inputs:  F_M (B_i×N_m×d, Eq.1)   F_R (B_i×N_r×d, Eq.2)   F_G (B_t×N_c×d, Eq.16) + token_mask
Part 1  IFA  Eq.(17)–(22):  F_M, F_R  →  F_MR  (B_i×(N_m+N_r)×d)
Part 2  IGA  Eq.(23)–(28):  F_R, F_G  →  F_RG = T_RG  (B_i×B_t×d)
outputs (Fig. 2, via Eq. 29 means):
   V_M  = mean_rows(F_M)        global visual       (B_i×d)
   V_R  = mean_rows(F_R)        regional visual     (B_i×d)  = E_R
   V_MR = mean_rows(F_MR)       final visual        (B_i×d)
   T_G  = masked_mean(F_G)      global textual      (B_t×d)  = E_G
   T_RG                         final textual       (B_i×B_t×d)   — not averaged (see §6)
```

Map of the ROAM concepts onto the equations. Every one must be traceable in code comments:

| Concept | Where | Equation(s) |
|---|---|---|
| Fusion of the distinct visual parts (multiscale + regional) | IFA | Eq. (22): concat along rows, then the linear head |
| Attention scoring, intra-modal (multiscale ↔ regional) | IFA | Eq. (19) S_MR = σ(F'_M F'_R^T) |
| Attention scoring, cross-modal (regional ↔ text) | IGA | Eq. (26) S_RG = σ(F'_R F'_G^T) |
| Enriching one representation by another | IFA / IGA | Eq. (20) regional → multiscale; Eq. (21) multiscale → regional; Eq. (27) regional → text |
| Joint enrichment | IFA / IGA | Eq. (22) joint linear head over both enriched sets; Eq. (28) nonlinear head on the guided text |
| Regional orientation | both | the same F_R tensor feeds Eq. (18) and Eq. (23) |

Implementation requirements:
1. **No reimplementation of IFA.** ROAM holds a reference to the **same** IFA module instance that `visual_unit` owns (`roam.ifa is visual_unit.<ifa attribute>`), plus the IGA module.
   - `ROAM.forward(F_M, F_R, F_G, token_mask)` calls `self.ifa` and `self.iga`.
   - `visual_unit.forward` also runs IFA internally (Phase 1 can't be changed). The full model uses **ROAM's** outputs and discards the duplicate. That costs a few 512×512 matrix products. Do not edit `visual_unit.py` to avoid it.
2. **Shared F_R.** Exactly one F_R tensor (from Eq. 2) is passed to both parts. It is not recomputed and not copied. Gradients into `fc_r` (Eq. 2) must arrive from both branches.
3. **No duplicate parameters.** IFA's parameters appear once in the full model's parameter list; deduplicate by `id`. ROAM's own new parameters are exactly IGA's.

## 8. Full forward model and pair data — `dove_cxr/models/dove.py`, `dove_cxr/data/pair_dataset.py`

- **`DOVE`** combines:
  - visual: `visual_unit`, with cached inputs, giving F_M and F_R;
  - text: `TextEncoder` → `DTGA`, giving F_G and the mask;
  - fusion: `ROAM`.
  `forward(batch)` returns all ROAM outputs plus the intermediates (`H_f, H_b, T_f, T_b, P_f, P_b, T_c, F_G, E_R, E_G, F'_R_iga, F'_G, S_RG_logits, S_RG, F_RplusG, F_RG` and IFA's dict).
- **Similarity matrices,** exposed for Phase 3, with no loss applied:
  - `S_main[i,j] = cos(V_MR[i], T_RG[i,j])`
  - `S_glob[i,j] = cos(V_M[i], T_G[j])`
- **`PairDataset(split)`** joins `CachedFeatureDataset` with the token cache via `dicom_id`/`report_key`, using the shared split filter (`eval_keep` for validate/test).
  - Collate pads ids with 0 and returns `lengths` and `token_mask`.
  - Shuffling uses a seeded generator.
- **Expected trainable parameters,** at V ≈ 5,051:

| Module | Calculation | Count |
|---|---|---|
| visual (Phase 1) | — | 3,806,208 |
| embedding | V × 200 | ≈ 1,010,200 |
| BiGRU | 2 × 3 × (200·512 + 512·512 + 2·512) | 2,193,408 |
| GA × 2 | 2 × 4 × (512² + 512) | 2,101,248 |
| F × 2 | 2 × 2 × (512² + 512) | 1,050,624 |
| MLP, Eq. (16) | 2 × (512² + 512) | 525,312 |
| IGA lin_R + lin_G | 2 × (512² + 512) | 525,312 |
| IGA MLP, Eq. (28) | 2 × (512² + 512) | 525,312 |
| **Total** | | **≈ 11.74M** (the embedding row depends on the exact V) |

---

## 9. Tests

**Step 2B tests:**
1. **Tokenizer parity** with `docs/text_report.md`. **Truncation:** the impression is never cut unless it alone exceeds L_max; length ≤ L_max; order is findings then impression.
2. **BioWordVec:** the streaming reader matches gensim bitwise on the first 1,000 entries. `emb_init.npy` rows equal the source vectors for found words; `<pad>` is zero.
3. **Shapes** for every output at B_i = B_t = 4 with mixed text lengths.
4. **Fidelity in float64, ≤ 1e-10** against naive references written with explicit loops and the modules' own weights:
   - GA, including the 2-head split and masking;
   - DTGA, Eq. (12)–(16);
   - IGA, looping literally over i and j through Eq. (23)–(28).
5. **Padding invariance:** F_G at real positions and T_G are unchanged when a text is run alone vs. padded among longer texts.
6. **GRU packing:** the backward state at position 0 equals running GRU^b on the unpadded text alone.
7. **IGA properties:**
   - E_R equals Phase 1's V_R for the same inputs;
   - F_R⊕G(i)[j] − F'_G[j] is the same vector for all j;
   - image chunking gives identical T_RG;
   - changing one text in the batch changes T_RG for the other texts but not their T_G (documents the batch dependence).
8. **Gradient flow** (dummy loss = S_main.sum() + S_glob.sum()):
   - every trainable parameter gets a non-None, non-zero gradient;
   - frozen parameters and BatchNorm statistics are unchanged.

**Step 2C tests:**

9. **ROAM equivalence:** `roam.ifa is visual_unit`'s IFA instance. ROAM's F_MR equals `visual_unit`'s F_MR bitwise. ROAM's IGA outputs equal the standalone IGA's.
10. **ROAM fidelity:** a naive float64 reference of the whole ROAM, Eq. (17)–(28) plus the Eq. (29) means, matches within 1e-10.
11. **Shared orientation:** with a dummy loss on V_MR only, and separately on T_RG only, `fc_r` (Eq. 2) receives a non-zero gradient in both cases.
12. **No duplicate parameters;** per-module counts match §8.
13. **Smoke test** on one real batch, B_i = B_t = 100, from the caches, on GPU, forward + backward with the dummy loss. Report:
    - time and peak GPU memory;
    - mean/std of the pre-sigmoid logits of S_MR (Eq. 19), S_RG (Eq. 26) and G (Eq. 8), as a saturation monitor;
    - mean/std of the diagonal vs. off-diagonal of S_main and S_glob (untrained, for reference);
    - no NaN or Inf.
14. **All Phase 1 tests pass;** Phase 1 model files are byte-identical.

## 10. Design decisions to log (Phase 2)
1. Text = findings + impression; truncation protects the impression; L_max = 160.
2. Tokenizer; vocab min_count 5 from train only.
3. BioWordVec (200-d, PubMed + MIMIC-III): file and sha256, coverage, OOV initialization, no projection to 300, the leakage note.
4. Word embeddings trainable.
5. BiGRU: 1 layer, packed.
6. GA: 2 heads, √d_h, no output projection, key masking.
7. DTGA: one G and one F per direction, reused; F ends in a sigmoid.
8. Masked means for E_G / T_G; E_R = V_R.
9. IGA: interpretation I1; T_RG not averaged; separate W_R; the batch-dependence property.
10. ROAM: reuses the Phase 1 IFA instance; a single shared F_R; IFA computed twice in the full model, which is harmless.
11. `text_augment` is not used.

## 11. Phase 3 (not now)
- Loss, Eq. (30)–(31): the sum over negatives, α = 0.2, λ_g = 10, the false-negative masking flag.
- Training: Adam, lr 2e-4, ×0.7 every 20 epochs, 50 epochs, B = 100, best-on-validate selection.
- Evaluation: R@1/5/10 and mR; a fixed IGA text-batching protocol; duplicate-aware recall; the provisional-split warning.
- The Fig. 10 distance analysis.
