# Validation pipeline: small-sample toxicogenomic classifier stress-test (PFBS / GSE319292).
# R >= 4.5.2. Seeds are set per step (with_seed), so each step's randomness is isolated.
# Optional: RhpcBLASctl thread pinning below bit-stabilizes the mixOmics tuning layer.
# It was NOT used for any run reported in the manuscript; conclusion-layer results are
# identical with or without it. Install only to bit-match archived tuning-layer output.

rm(list = ls())
cat("\014")
Sys.setenv(LANG = "en")
Sys.setlocale("LC_ALL", "English")
graphics.off()

Sys.setenv(OMP_NUM_THREADS        = "1",
           OPENBLAS_NUM_THREADS   = "1",
           MKL_NUM_THREADS        = "1",
           BLIS_NUM_THREADS       = "1",
           VECLIB_MAXIMUM_THREADS = "1")

setwd("DIRECTORY")
cat("Working directory set.\n")
dir.create("output/figures", recursive = TRUE, showWarnings = FALSE)
dir.create("output/tables",  recursive = TRUE, showWarnings = FALSE)
cat("Output folders ready.\n")
set.seed(125)

# ==============================================================================
# SECTION 0: LIBRARIES AND HELPERS
# ==============================================================================
suppressMessages({
  library(readxl)
  library(data.table)
  library(mixOmics)
  library(ggplot2)
  library(limma)
  library(glmnet)
  library(randomForest)
  library(drc)
  library(boot)
  library(caret)
})

splsda             <- mixOmics::splsda
background.predict <- mixOmics::background.predict
perf               <- mixOmics::perf
tune.splsda        <- mixOmics::tune.splsda
selectVar          <- mixOmics::selectVar
auroc              <- mixOmics::auroc

BiocParallel::register(BiocParallel::SerialParam())
if (requireNamespace("RhpcBLASctl", quietly = TRUE)) {
  RhpcBLASctl::blas_set_num_threads(1)
  RhpcBLASctl::omp_set_num_threads(1)
}

with_seed <- function(seed, expr) {
  set.seed(seed)
  expr
}

impute_col <- function(x) { x[is.na(x)] <- mean(x, na.rm = TRUE); x }

clean_symbol <- function(x) {
  gsub("[-_][0-9]+$", "", x)
}

safe_pdf <- function(path, ...) {
  dir.create(dirname(path), recursive = TRUE, showWarnings = FALSE)
  pdf(path, ...)
}
safe_write_csv <- function(x, path, ...) {
  dir.create(dirname(path), recursive = TRUE, showWarnings = FALSE)
  write.csv(x, path, ...)
}
safe_sink <- function(path, ...) {
  dir.create(dirname(path), recursive = TRUE, showWarnings = FALSE)
  sink(path, ...)
}

setup_plot_theme <- function() {
  par(mar = c(5, 5.5, 3.5, 1.5), family = "sans", cex.axis = 0.9,
      cex.lab = 1.0, cex.main = 1.15, las = 1, bty = "l",
      col.axis = "grey20", col.lab = "grey20", fg = "grey30")
}
COLOR_PRIMARY   <- "#3B6FA0"
COLOR_ACCENT    <- "#B23A2E"
COLOR_SECONDARY <- "#C0693F"
COLOR_MUTED     <- "grey85"

plot_confusion_matrix <- function(cm, title_txt, subtitle_txt = NULL) {
  pred_classes <- rownames(cm)
  actual_classes <- colnames(cm)
  n_pred <- length(pred_classes)
  n_actual <- length(actual_classes)
  par(mar = c(5, 6, 3.5, 2), family = "sans", cex.axis = 0.85,
      col.axis = "grey20", col.lab = "grey20")
  mat_for_image <- t(cm[n_pred:1, , drop = FALSE])
  image(x = seq_len(n_actual), y = seq_len(n_pred), z = mat_for_image,
        col = colorRampPalette(c("grey96", COLOR_PRIMARY))(50),
        axes = FALSE, xlab = "", ylab = "")
  axis(1, at = seq_len(n_actual), labels = actual_classes, cex.axis = 0.85)
  axis(2, at = seq_len(n_pred), labels = rev(pred_classes), cex.axis = 0.85)
  maxval <- max(cm)
  for (i in seq_len(n_pred)) {
    for (j in seq_len(n_actual)) {
      val <- cm[i, j]
      text(j, n_pred - i + 1, val, cex = 1.2,
           col = if (val > maxval * 0.5) "white" else "grey20")
    }
  }
  title(main = title_txt, line = if (!is.null(subtitle_txt)) 2.2 else 1.2)
  if (!is.null(subtitle_txt)) mtext(subtitle_txt, side = 3, line = 0.8, cex = 0.85, col = "grey40")
  title(xlab = "Actual", ylab = "Predicted", line = 3.2)
}

plot_accuracy_comparison <- function(labels, accs, bers, colors, chance_rate, title_txt) {
  setup_plot_theme()
  bp <- barplot(accs, names.arg = labels, col = colors, border = NA,
                ylim = c(0, max(accs) * 1.28), ylab = "Classification accuracy (%)",
                main = title_txt, cex.names = 0.8)
  abline(h = chance_rate * 100, lty = 2, col = "grey50")
  text(max(bp) + 0.4, chance_rate * 100, sprintf("chance = %.1f%%", chance_rate * 100),
       col = "grey50", cex = 0.8, adj = c(1, -0.6), xpd = TRUE)
  text(bp, accs, sprintf("%.1f%%\nBER=%.3f", accs, bers), pos = 3, cex = 0.8, xpd = TRUE)
}

plot_fdr_bonferroni <- function(summary_table, title_txt, subtitle_txt = NULL) {
  setup_plot_theme()
  mat <- rbind(FDR = summary_table$FDR_0.05, Bonferroni = summary_table$Bonferroni)
  colnames(mat) <- summary_table$test
  bp <- barplot(mat, beside = TRUE, col = c(COLOR_PRIMARY, COLOR_SECONDARY), border = NA,
                ylim = c(0, max(mat) * 1.25), ylab = "Significant features",
                main = title_txt, legend.text = c("FDR < 0.05", "Bonferroni"),
                args.legend = list(bty = "n", cex = 0.85), cex.names = 0.85)
  text(bp, mat, mat, pos = 3, cex = 0.75, xpd = TRUE)
  if (!is.null(subtitle_txt)) mtext(subtitle_txt, side = 3, line = 0.4, cex = 0.85, col = "grey40")
}

ber_from_pred <- function(pred, actual) {
  cm <- table(Predicted = factor(pred, levels = levels(actual)), Actual = actual)
  recall <- diag(cm) / colSums(cm)
  mean(1 - recall, na.rm = TRUE)
}

plot_bmd_convergence <- function(n_converged, n_tested, title_txt) {
  setup_plot_theme()
  vals <- c(n_converged, n_tested - n_converged)
  bp <- barplot(vals, names.arg = c("Converged", "Not converged"),
                col = c(COLOR_PRIMARY, COLOR_MUTED), border = NA,
                ylim = c(0, n_tested * 1.2), ylab = "Top transcripts",
                main = title_txt)
  text(bp, vals, sprintf("%d/%d", vals, n_tested), pos = 3, cex = 0.9, xpd = TRUE)
}

plot_nrepeat_stabilization <- function(stab_table, chosen_nrepeat, tol, title_txt) {
  setup_plot_theme()
  plot(stab_table$nrepeat, stab_table$mean_BER, type = "b", pch = 19,
       col = COLOR_PRIMARY, xlab = "nrepeat", ylab = "Mean cross-validated BER",
       main = title_txt)
  abline(v = chosen_nrepeat, lty = 2, col = COLOR_ACCENT, lwd = 1.5)
  text(chosen_nrepeat, max(stab_table$mean_BER), sprintf("selected: %d", chosen_nrepeat),
       col = COLOR_ACCENT, pos = 4, cex = 0.85, xpd = TRUE)
  mtext(sprintf("Selected as smallest nrepeat with |change| < %.3f between successive candidates", tol),
        side = 3, line = 0.4, cex = 0.8, col = "grey40")
}

DATA_DIR <- "DIRECTORY"

resolve_path <- function(filename) {
  candidates <- unique(c(file.path(DATA_DIR, filename), filename,
                          file.path("data", filename), file.path("..", filename)))
  found <- candidates[file.exists(candidates)]
  if (length(found) > 0) return(found[1])

  acc_match <- regmatches(filename, regexpr("^GSE[0-9]+", filename))
  if (length(acc_match) == 0 || acc_match == "") {
    stop("\n\nCould not find '", filename, "'.\nLooked in:\n  - ",
         paste(normalizePath(candidates, mustWork = FALSE), collapse = "\n  - "),
         "\n\nThis filename has no recognizable GSE accession prefix, so it ",
         "cannot be auto-downloaded. Place it in DATA_DIR manually.\n",
         "Current working directory: ", getwd(), "\n",
         call. = FALSE)
  }

  dir.create(DATA_DIR, recursive = TRUE, showWarnings = FALSE)
  dest <- file.path(DATA_DIR, filename)
  url <- sprintf("https://www.ncbi.nlm.nih.gov/geo/download/?acc=%s&format=file&file=%s",
                 acc_match, URLencode(filename, reserved = TRUE))
  cat(sprintf("  '%s' not found locally -- attempting download from GEO (%s)...\n",
              filename, acc_match))
  cat(sprintf("  URL: %s\n", url))

  dl_ok <- tryCatch({
    download.file(url, destfile = dest, mode = "wb", quiet = FALSE)
    TRUE
  }, error = function(e) {
    cat("  Download failed:", conditionMessage(e), "\n")
    FALSE
  })

  if (!dl_ok || !file.exists(dest) || file.info(dest)$size == 0) {
    if (file.exists(dest)) file.remove(dest)
    stop("\n\nAuto-download failed for '", filename, "'.\n",
         "Tried: ", url, "\n\n",
         "Please download it manually from the GEO accession page:\n",
         "  https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=", acc_match, "\n",
         "and place it in:\n  ", DATA_DIR, "\n",
         call. = FALSE)
  }
  cat(sprintf("  Downloaded successfully -> %s (%.2f MB)\n", dest, file.info(dest)$size / 1e6))
  dest
}

CONFIRMED_NCOMP_PFBS <- 2
CONFIRMED_KEEPX_PFBS <- c(20, 201)
CONFIRMED_NCOMP_GSE  <- 2
CONFIRMED_KEEPX_GSE  <- c(60, 60)

# ==============================================================================
# SECTION 1: LOAD RAW DATA -- GSE228670 (PFBS, case study 1)
# ==============================================================================
cat("\n[GSE228670] Reading raw xlsx...\n")
xlsx_path_pfbs <- resolve_path("GSE228670_transcripts.deg.xlsx")
raw_pfbs <- read_excel(xlsx_path_pfbs)

tpm_cols_pfbs <- grep("^EXP:sample_.*:TPM$", colnames(raw_pfbs), value = TRUE)
expr_full_pfbs <- as.matrix(raw_pfbs[, tpm_cols_pfbs])
rownames(expr_full_pfbs) <- raw_pfbs[["TranId"]]
colnames(expr_full_pfbs) <- gsub("^EXP:(sample_[^:]+):TPM$", "\\1", tpm_cols_pfbs)

subchronic_idx <- grepl("^sample_0_",   colnames(expr_full_pfbs)) |
  grepl("^sample_7_",   colnames(expr_full_pfbs)) |
  grepl("^sample_70_",  colnames(expr_full_pfbs)) |
  grepl("^sample_700_", colnames(expr_full_pfbs))

X1 <- t(expr_full_pfbs[, subchronic_idx])
Y1 <- as.factor(c("Con", "Con", "Con",
                   "PFBS7", "PFBS7", "PFBS7",
                   "PFBS70", "PFBS70", "PFBS70",
                   "PFBS700", "PFBS700", "PFBS700"))
dose_num_pfbs <- c(Con = 0, PFBS7 = 7, PFBS70 = 70, PFBS700 = 700)[as.character(Y1)]

X1[X1 < 0] <- 0
X1 <- log2(X1 + 1)
X1 <- apply(X1, 2, impute_col)
nzv_idx_pfbs <- caret::nearZeroVar(X1, freqCut = 90 / 10, uniqueCut = 20)
X1 <- X1[, -nzv_idx_pfbs, drop = FALSE]
cat("PFBS matrix after NZV filtering:", nrow(X1), "samples x", ncol(X1), "transcripts\n")

tx2sym <- setNames(as.character(raw_pfbs[["Symbol"]]), as.character(raw_pfbs[["TranId"]]))

# ==============================================================================
# SECTION 2: LOAD RAW DATA -- GSE319292 (arsenic/uranium, case study 2)
# ==============================================================================
cat("\n[GSE319292] Reading raw fpkm.txt.gz...\n")
fpkm_path_gse <- resolve_path("GSE319292_fpkm.txt.gz")
raw_gse <- read.delim(gzfile(fpkm_path_gse), header = TRUE, check.names = FALSE,
                       stringsAsFactors = FALSE)

dup_n_gse <- sum(duplicated(raw_gse[[1]]))
if (dup_n_gse > 0) cat("Duplicate geneIDs found:", dup_n_gse, "-- aggregating by mean.\n")
agg_gse <- aggregate(raw_gse[, -1], by = list(geneID = raw_gse[[1]]), mean)
expr_mat_gse <- as.matrix(agg_gse[, -1])
rownames(expr_mat_gse) <- agg_gse$geneID
cat("Loaded:", nrow(expr_mat_gse), "genes x", ncol(expr_mat_gse), "samples\n")

n_nonfinite_gse <- sum(!is.finite(expr_mat_gse))
if (n_nonfinite_gse > 0) {
  cat("Non-finite values found:", n_nonfinite_gse, "-- mean-imputing per gene.\n")
  impute_row <- function(x) { x[!is.finite(x)] <- mean(x[is.finite(x)]); x }
  expr_mat_gse <- t(apply(expr_mat_gse, 1, impute_row))
  still_bad_gse <- !apply(expr_mat_gse, 1, function(x) all(is.finite(x)))
  if (any(still_bad_gse)) expr_mat_gse <- expr_mat_gse[!still_bad_gse, ]
}
stopifnot(all(is.finite(expr_mat_gse)))

group_from_colname_gse <- function(cn) {
  if (grepl("^DrVeh", cn)) "Veh"
  else if (grepl("^DrAsL", cn)) "AsL"
  else if (grepl("^DrAsH", cn)) "AsH"
  else if (grepl("^DrUL", cn)) "UL"
  else if (grepl("^DrUH", cn)) "UH"
  else if (grepl("^DrAsU", cn)) "AsU"
  else NA
}
Y2 <- factor(vapply(colnames(expr_mat_gse), group_from_colname_gse, character(1)),
             levels = c("Veh", "AsL", "AsH", "UL", "UH", "AsU"))
stopifnot(!any(is.na(Y2)))
cat("Group assignment:\n"); print(table(Y2))
dose_num_gse <- c(Veh = 0, AsL = 1, AsH = 10, UL = 30, UH = 300, AsU = 1)[as.character(Y2)]

keep_gse <- rowMeans(expr_mat_gse) >= 1 & apply(expr_mat_gse, 1, var) > 1e-6
X2 <- t(expr_mat_gse[keep_gse, ])
cat("GSE319292 matrix after filtering:", nrow(X2), "samples x", ncol(X2), "genes\n")

# ==============================================================================
# SECTION 2B: nrepeat STABILIZATION CHECK (both datasets)
# nrepeat is determined empirically per dataset: perf() is run at increasing
# candidate values and the selected nrepeat is the smallest candidate whose
# mean CV BER changes by less than STABILITY_TOL from the previous candidate
# AND stays within STABILITY_TOL of every later candidate.
# ==============================================================================
STABILITY_TOL <- 0.01
NREPEAT_CANDIDATES <- c(10, 20, 50, 100, 200)

stabilize_nrepeat <- function(X, Y, ncomp, folds, candidates, tag, tol = STABILITY_TOL) {
  cat(sprintf("\n[%s] nrepeat stabilization check (ncomp=%d, folds=%d)\n", tag, ncomp, folds))
  fit_tmp <- splsda(X, Y, ncomp = ncomp)
  mean_ber <- numeric(length(candidates))
  for (i in seq_along(candidates)) {
    perf_tmp <- with_seed(125, suppressWarnings(
      perf(fit_tmp, validation = "Mfold", folds = folds,
           nrepeat = candidates[i], progressBar = FALSE)))
    mean_ber[i] <- mean(perf_tmp$error.rate$BER[, "max.dist"])
    cat(sprintf("  nrepeat=%-4d mean BER (all components, max.dist) = %.4f\n",
                candidates[i], mean_ber[i]))
  }

  diffs <- abs(diff(mean_ber))
  stable_idx <- which(diffs < tol)
  chosen <- NA_integer_
  chosen_from <- NA_integer_
  for (idx in stable_idx) {
    candidate_val <- candidates[idx + 1]
    later_vals <- mean_ber[(idx + 1):length(candidates)]
    if (all(abs(later_vals - mean_ber[idx + 1]) < tol)) {
      chosen <- candidate_val
      chosen_from <- candidates[idx]
      break
    }
  }
  if (is.na(chosen)) {
    chosen <- candidates[length(candidates)]
    cat(sprintf("  No candidate held within %.3f of ALL later candidates (sequence did not\n", tol))
    cat(sprintf("  cleanly stabilize); defaulting to largest candidate (nrepeat = %d).\n", chosen))
  } else {
    cat(sprintf("  Selected nrepeat = %d (change < %.3f between nrepeat=%d and nrepeat=%d, AND\n",
                chosen, tol, chosen_from, chosen))
    cat(sprintf("  held within %.3f of every larger candidate tested)\n", tol))
  }
  stabilization_table <- data.frame(dataset = tag, nrepeat = candidates, mean_BER = round(mean_ber, 4))
  list(nrepeat = chosen, table = stabilization_table)
}

stab_pfbs <- stabilize_nrepeat(X1, Y1, ncomp = 4, folds = 3,
                                candidates = NREPEAT_CANDIDATES, tag = "PFBS")
NREPEAT_PFBS <- stab_pfbs$nrepeat
safe_write_csv(stab_pfbs$table, "output/tables/Table_PFBS_nrepeat_stabilization.csv", row.names = FALSE)

stab_gse <- stabilize_nrepeat(X2, Y2, ncomp = 3, folds = 4,
                               candidates = NREPEAT_CANDIDATES, tag = "GSE319292")
NREPEAT_GSE <- stab_gse$nrepeat
safe_write_csv(stab_gse$table, "output/tables/Table_GSE319292_nrepeat_stabilization.csv", row.names = FALSE)

cat(sprintf("\nStabilized nrepeat -> PFBS: %d | GSE319292: %d\n", NREPEAT_PFBS, NREPEAT_GSE))

# ==============================================================================
# SECTION 3: BASELINE PCA + sPLS-DA TUNING (PFBS)
# ==============================================================================
cat("\n[PFBS] PCA + sPLS-DA tuning\n")
pca_pfbs <- pca(X1, ncomp = 5, center = TRUE, scale = TRUE)
safe_pdf("output/figures/PFBS_PCA_screeplot.pdf", width = 6, height = 5)
setup_plot_theme()
plot(pca_pfbs, main = "")
dev.off()

splsda_init_pfbs <- splsda(X1, Y1, ncomp = 4)
perf_init_pfbs <- with_seed(125, perf(splsda_init_pfbs, validation = "Mfold", folds = 3,
                                       nrepeat = NREPEAT_PFBS, progressBar = TRUE, auc = TRUE))
safe_pdf("output/figures/PFBS_error_rate.pdf", width = 8, height = 5.5)
setup_plot_theme()
plot(perf_init_pfbs, sd = TRUE, legend.position = "horizontal")
dev.off()

list_keepX_pfbs <- sort(unique(round(exp(seq(log(1), log(300), length.out = 30)))))
tune_pfbs <- with_seed(125, tune.splsda(X1, Y1, ncomp = 2, validation = "Mfold", folds = 3,
                                         nrepeat = NREPEAT_PFBS, dist = "max.dist", measure = "BER",
                                         test.keepX = list_keepX_pfbs, progressBar = TRUE))
cat("  Tuner's own choice -> ncomp =", tune_pfbs$choice.ncomp$ncomp,
    "| keepX =", paste(tune_pfbs$choice.keepX[seq_len(tune_pfbs$choice.ncomp$ncomp)], collapse = "/"), "\n")
safe_pdf("output/figures/PFBS_BER_vs_features.pdf", width = 8, height = 5.5)
setup_plot_theme()
plot(tune_pfbs)
dev.off()

# ==============================================================================
# SECTION 4: STEP 1 (PFBS) -- TUNER-ONLY VS. AUTHOR-SELECTED CONFIGURATION
# ==============================================================================
fit_and_score_splsda <- function(X, Y, ncomp, keepX, cv_folds, cv_nrepeat, label) {
  fit <- with_seed(125, splsda(X, Y, ncomp = ncomp, keepX = keepX))
  perf_fit <- with_seed(125, perf(fit, folds = cv_folds, nrepeat = cv_nrepeat,
                                   validation = "Mfold", dist = "max.dist", progressBar = TRUE))
  ber <- perf_fit$error.rate$BER[paste0("comp", ncomp), "max.dist"]
  pred_array <- perf_fit$class$max.dist[, , paste0("comp", ncomp)]
  majority_vote <- apply(pred_array, 1, function(x) names(sort(table(x), decreasing = TRUE))[1])
  cm <- table(Predicted = majority_vote, Actual = Y)
  acc <- sum(diag(cm)) / sum(cm)
  cat(sprintf("  [%s] ncomp=%d keepX=%s -> BER=%.4f, accuracy=%d/%d (%.1f%%)\n",
              label, ncomp, paste(keepX, collapse = "/"), ber, sum(diag(cm)), sum(cm), acc * 100))
  list(model = fit, perf = perf_fit, ber = ber, cm = cm, acc = acc, ncomp = ncomp, keepX = keepX)
}

cat("\n[PFBS] Step 1 -- tuner's own choice vs. author-selected configuration\n")
tuner_ncomp_pfbs <- tune_pfbs$choice.ncomp$ncomp
tuner_keepX_pfbs <- tune_pfbs$choice.keepX[seq_len(tuner_ncomp_pfbs)]

confirmed_pfbs  <- fit_and_score_splsda(X1, Y1, CONFIRMED_NCOMP_PFBS, CONFIRMED_KEEPX_PFBS,
                                         3, NREPEAT_PFBS, "author-selected")
tuneronly_pfbs  <- fit_and_score_splsda(X1, Y1, tuner_ncomp_pfbs, tuner_keepX_pfbs,
                                         3, NREPEAT_PFBS, "tuner-only (zero override)")

step1_pfbs_table <- data.frame(
  model = c("Author-selected (confirmed)", "Tuner-only (zero override)"),
  ncomp = c(confirmed_pfbs$ncomp, tuneronly_pfbs$ncomp),
  keepX = c(paste(confirmed_pfbs$keepX, collapse = "/"), paste(tuneronly_pfbs$keepX, collapse = "/")),
  BER = round(c(confirmed_pfbs$ber, tuneronly_pfbs$ber), 4),
  accuracy_pct = round(c(confirmed_pfbs$acc, tuneronly_pfbs$acc) * 100, 1)
)
print(step1_pfbs_table, row.names = FALSE)
safe_write_csv(step1_pfbs_table, "output/tables/Table1_PFBS_tuner_vs_confirmed.csv", row.names = FALSE)

final_splsda_pfbs <- confirmed_pfbs$model

cat("\n[PFBS] Reproducing original thesis methodology (naive resubstitution, ncomp=2 keepX=20/201)\n")
naive_fit_pfbs <- with_seed(125, splsda(X1, Y1, ncomp = CONFIRMED_NCOMP_PFBS, keepX = CONFIRMED_KEEPX_PFBS))
naive_pred_pfbs <- predict(naive_fit_pfbs, newdata = X1)
naive_class_pfbs <- naive_pred_pfbs$class$max.dist[, CONFIRMED_NCOMP_PFBS]
naive_cm_pfbs <- table(Predicted = naive_class_pfbs, Actual = Y1)
naive_acc_pfbs <- sum(diag(naive_cm_pfbs)) / sum(naive_cm_pfbs)

naive_per_class_err <- 1 - diag(naive_cm_pfbs) / colSums(naive_cm_pfbs)
naive_ber_pfbs <- mean(naive_per_class_err)
cat(sprintf("  Naive resubstitution: BER=%.4f, accuracy=%d/%d (%.1f%%)\n",
            naive_ber_pfbs, sum(diag(naive_cm_pfbs)), sum(naive_cm_pfbs), naive_acc_pfbs * 100))
print(naive_cm_pfbs)

naive_auc_pfbs <- tryCatch({
  auc_result <- auroc(naive_fit_pfbs, roc.comp = CONFIRMED_NCOMP_PFBS, print = FALSE)
  print(auc_result)
  auc_result
}, error = function(e) {
  cat("  auroc() failed:", conditionMessage(e), "\n")
  NULL
})

naive_vs_nested_table <- data.frame(
  evaluation = c("Naive resubstitution (reproduces original thesis)", "Nested cross-validation (this study)"),
  ncomp = CONFIRMED_NCOMP_PFBS,
  keepX = paste(CONFIRMED_KEEPX_PFBS, collapse = "/"),
  BER = round(c(naive_ber_pfbs, confirmed_pfbs$ber), 4),
  accuracy_pct = round(c(naive_acc_pfbs, confirmed_pfbs$acc) * 100, 1)
)
print(naive_vs_nested_table, row.names = FALSE)
safe_write_csv(naive_vs_nested_table, "output/tables/Table1b_PFBS_naive_vs_nested.csv", row.names = FALSE)
safe_write_csv(as.data.frame.matrix(naive_cm_pfbs),
          "output/tables/Table_PFBS_naive_resubstitution_confusion_matrix.csv")

# ==============================================================================
# SECTION 5: STEP 2 + STEP 3 (PFBS) -- NESTED LOOCV INDEPENDENT ALGORITHM,
# THEN LABEL-PERMUTATION TEST
# Feature selection (limma F-test ranking) is redone inside every fold, on
# training data only.
# ==============================================================================
.dangerous_ground_count <- 0
run_quiet <- function(expr) {
  withCallingHandlers(
    expr,
    warning = function(w) {
      if (grepl("dangerous ground", conditionMessage(w))) {
        .dangerous_ground_count <<- .dangerous_ground_count + 1
        invokeRestart("muffleWarning")
      }
    }
  )
}

nested_loocv_once <- function(x_ml, y_ml, top_n, rf_ntree = 1000) {
  n <- nrow(x_ml)
  pred_en <- character(n)
  pred_rf <- character(n)
  for (i in seq_len(n)) {
    train_idx <- setdiff(seq_len(n), i)

    design <- model.matrix(~y_ml[train_idx])
    fit_i <- eBayes(lmFit(t(x_ml[train_idx, , drop = FALSE]), design))
    f_pvals_i <- topTable(fit_i, coef = 2:ncol(design), number = Inf, sort.by = "none")$P.Value
    feat_i <- colnames(x_ml)[order(f_pvals_i)[seq_len(min(top_n, ncol(x_ml)))]]

    path_i <- run_quiet(glmnet(x_ml[train_idx, feat_i, drop = FALSE], y_ml[train_idx], family = "multinomial"))
    lambda_fixed <- path_i$lambda[max(1, round(length(path_i$lambda) * 0.3))]
    pred_en[i] <- as.character(predict(path_i, newx = x_ml[i, feat_i, drop = FALSE],
                                        s = lambda_fixed, type = "class"))

    rf_i <- with_seed(125 + i, randomForest(x = x_ml[train_idx, feat_i, drop = FALSE],
                                             y = y_ml[train_idx], ntree = rf_ntree))
    pred_rf[i] <- as.character(predict(rf_i, newdata = x_ml[i, feat_i, drop = FALSE]))
  }
  list(pred_en = pred_en, pred_rf = pred_rf,
       acc_en = mean(pred_en == as.character(y_ml)), acc_rf = mean(pred_rf == as.character(y_ml)))
}

cat("\n[PFBS] Step 2 -- nested LOOCV, independent algorithm (elastic net + RF)\n")
obs_pfbs <- nested_loocv_once(X1, Y1, top_n = 100)
cat(sprintf("  Elastic-net accuracy: %.3f | Random-forest accuracy: %.3f\n", obs_pfbs$acc_en, obs_pfbs$acc_rf))
loocv_pfbs_table <- data.frame(sample = rownames(X1), true = as.character(Y1),
                                predicted_en = obs_pfbs$pred_en, predicted_rf = obs_pfbs$pred_rf)
safe_write_csv(loocv_pfbs_table, "output/tables/Table_PFBS_Step2_LOOCV_predictions.csv", row.names = FALSE)

cat("\n[PFBS] Step 3 -- label-permutation test (1000 shuffles)\n")
n_perm_pfbs <- 1000
perm_acc_pfbs <- numeric(n_perm_pfbs)
pb_pfbs <- txtProgressBar(min = 0, max = n_perm_pfbs, style = 3)
for (p in seq_len(n_perm_pfbs)) {
  y_perm <- with_seed(3000 + p, sample(Y1))
  perm_acc_pfbs[p] <- nested_loocv_once(X1, y_perm, top_n = 100)$acc_en
  setTxtProgressBar(pb_pfbs, p)
}
close(pb_pfbs)
p_value_pfbs <- (sum(perm_acc_pfbs >= obs_pfbs$acc_en) + 1) / (n_perm_pfbs + 1)
cat(sprintf("  Permutation-null mean: %.3f | empirical p = %.4f\n", mean(perm_acc_pfbs), p_value_pfbs))
perm_summary_pfbs <- data.frame(dataset = "PFBS", n_shuffles = n_perm_pfbs,
                                 observed_acc_en = obs_pfbs$acc_en, null_mean = mean(perm_acc_pfbs),
                                 empirical_p = p_value_pfbs)
safe_write_csv(perm_summary_pfbs, "output/tables/Table_PFBS_Step3_permutation_summary.csv", row.names = FALSE)

# ==============================================================================
# SECTION 6: STEP 4 (PFBS) -- EXTERNAL VALIDATION ON GSE263667 (FBSA ARM)
# Maps transcripts to gene symbols, restricts to common genes, refits on the
# common-feature subset, and tests whether predicted class tracks the
# external dataset's own concentration ranking.
# ==============================================================================
step4_result <- tryCatch({
  cat("\n[PFBS] Step 4 -- external validation (GSE263667/FBSA)\n")

  ext_path <- resolve_path("GSE263667_Ind_PFAS_Master.txt.gz")
  ext_raw <- fread(ext_path, header = TRUE, data.table = FALSE)
  data_rows <- !grepl("^#", ext_raw[[1]])
  ext_raw <- ext_raw[data_rows, , drop = FALSE]
  colnames(ext_raw) <- gsub("FSBA", "FBSA", colnames(ext_raw))
  gene_ids_ext <- ext_raw[[1]]
  ext_mat <- apply(ext_raw[, -1, drop = FALSE], 2, function(x) suppressWarnings(as.numeric(x)))
  rownames(ext_mat) <- gene_ids_ext
  ext_mat <- ext_mat[rowSums(!is.na(ext_mat)) > 0, , drop = FALSE]
  fbsa_cols <- grep("^FBSA", colnames(ext_mat), value = TRUE)
  ext_fbsa <- ext_mat[, fbsa_cols, drop = FALSE]

  map_path <- resolve_path("ensembl_drerio_gene_symbol_map.tsv")
  sym_map <- read.delim(map_path, stringsAsFactors = FALSE, header = TRUE)
  colnames(sym_map)[1] <- "ensdarg"
  colnames(sym_map)[2] <- "gene_symbol"
  sym_map <- sym_map[sym_map$ensdarg != "" & sym_map$gene_symbol != "", ]

  model_symbols <- clean_symbol(tx2sym[colnames(X1)])
  unique_syms <- na.omit(unique(model_symbols))

  X1_sym <- do.call(cbind, lapply(unique_syms, function(g) {
    tx <- names(model_symbols)[!is.na(model_symbols) & model_symbols == g]
    tx <- tx[tx %in% colnames(X1)]
    if (length(tx) == 0) return(NULL)
    if (length(tx) == 1) { m <- X1[, tx, drop = FALSE]; colnames(m) <- g; return(m) }
    matrix(rowMeans(X1[, tx, drop = FALSE]), ncol = 1, dimnames = list(rownames(X1), g))
  }))

  ensdarg2sym <- setNames(sym_map$gene_symbol, sym_map$ensdarg)
  ext_symbols <- clean_symbol(ensdarg2sym[rownames(ext_fbsa)])
  ext_syms_unique <- na.omit(unique(ext_symbols))
  ext_sym_mat <- do.call(rbind, lapply(ext_syms_unique, function(g) {
    rows <- names(ext_symbols)[!is.na(ext_symbols) & ext_symbols == g]
    rows <- rows[rows %in% rownames(ext_fbsa)]
    if (length(rows) == 0) return(NULL)
    if (length(rows) == 1) { m <- ext_fbsa[rows, , drop = FALSE]; rownames(m) <- g; return(m) }
    matrix(colMeans(ext_fbsa[rows, , drop = FALSE]), nrow = 1, dimnames = list(g, colnames(ext_fbsa)))
  }))

  common_syms <- intersect(colnames(X1_sym), rownames(ext_sym_mat))
  cat("  Common genes (symbol-level, after suffix cleaning):", length(common_syms), "\n")
  if (length(common_syms) == 0) {
    stop("No common genes between GSE228670 and GSE263667 after symbol cleaning.")
  }
  X1_common <- X1_sym[, common_syms, drop = FALSE]
  ext_common <- ext_sym_mat[common_syms, , drop = FALSE]

  cat(sprintf("  [diagnostic] X1 (training, common genes) range: [%.3f, %.3f], median: %.3f\n",
              min(X1_common), max(X1_common), median(X1_common)))
  cat(sprintf("  [diagnostic] ext_common (external, common genes, pre-log2) range: [%.3f, %.3f], median: %.3f\n",
              min(ext_common, na.rm = TRUE), max(ext_common, na.rm = TRUE), median(ext_common, na.rm = TRUE)))

  ext_common[ext_common < 0] <- 0
  ext_common <- log2(ext_common + 1)
  ext_common <- apply(ext_common, 2, impute_col)
  ext_aln <- t(ext_common)
  cat(sprintf("  [diagnostic] ext_aln (external, common genes, post-log2) range: [%.3f, %.3f], median: %.3f\n",
              min(ext_aln), max(ext_aln), median(ext_aln)))

  zscore_cols <- function(mat) {
    mu <- colMeans(mat)
    sdv <- apply(mat, 2, sd)
    sdv[sdv == 0 | !is.finite(sdv)] <- 1
    scaled <- sweep(mat, 2, mu, "-")
    sweep(scaled, 2, sdv, "/")
  }
  X1_common_scaled <- zscore_cols(X1_common)
  ext_aln_scaled <- zscore_cols(ext_aln)
  cat(sprintf("  [diagnostic] X1 (training, post-standardization) range: [%.3f, %.3f], median: %.3f\n",
              min(X1_common_scaled), max(X1_common_scaled), median(X1_common_scaled)))
  cat(sprintf("  [diagnostic] ext_aln (external, post-standardization) range: [%.3f, %.3f], median: %.3f\n",
              min(ext_aln_scaled), max(ext_aln_scaled), median(ext_aln_scaled)))

  keepX_common <- pmin(CONFIRMED_KEEPX_PFBS, ncol(X1_common_scaled))
  model_common <- with_seed(125, splsda(X1_common_scaled, Y1, ncomp = CONFIRMED_NCOMP_PFBS,
                                         keepX = keepX_common))

  ext_pred <- predict(model_common, newdata = ext_aln_scaled)
  pred_class <- ext_pred$class$max.dist[, CONFIRMED_NCOMP_PFBS]
  pred_table <- table(Predicted = pred_class)
  print(pred_table)
  safe_write_csv(as.data.frame(pred_table), "output/tables/Table_PFBS_Step4_external_predictions.csv", row.names = FALSE)

  sn <- rownames(ext_aln)
  ext_conc <- rep(NA_real_, length(sn))
  ext_conc[grepl("_SC_", sn)]   <- 0
  ext_conc[grepl("_0001_", sn)] <- 0.003
  ext_conc[grepl("_01_", sn)]   <- 0.33
  ext_conc[grepl("_1_", sn)]    <- 3.34
  ext_conc[grepl("_5_", sn)]    <- 16.72
  conc_test <- suppressWarnings(cor.test(rank(ext_conc), rank(as.integer(factor(pred_class))),
                                          method = "spearman"))
  cat(sprintf("  Spearman rank concordance: rho=%.3f, p=%.3f\n", conc_test$estimate, conc_test$p.value))
  list(pred_table = pred_table, conc_test = conc_test)
}, error = function(e) {
  cat("[PFBS] Step 4 skipped -- required raw file(s) not found or format mismatch.\n")
  cat("Error:", conditionMessage(e), "\n")
  NULL
})

# ==============================================================================
# SECTION 7: STEP 5A (PFBS) -- CROSS-STUDY CONCORDANCE VS. GSE114356 (CONTROL VS. 32uM)
# GSE114356 files are Cuffdiff DE tables; log2(Ratio) is used directly as
# the external log-fold-change. Symbols are cleaned on both sides before
# matching.
# ==============================================================================
step5_result <- tryCatch({
  cat("\n[PFBS] Step 5a -- cross-study concordance (GSE114356, Control vs. 32uM)\n")

  conc_path <- resolve_path("GSE114356_Control-PFBS32uM.csv.gz")
  raw_conc <- fread(conc_path, header = TRUE, data.table = FALSE, check.names = FALSE)
  raw_conc <- raw_conc[raw_conc$Status == "OK" & raw_conc$Gene != "-" & !is.na(raw_conc$Gene), ]

  loadings_c1 <- final_splsda_pfbs$loadings$X[, 1]
  selected_tx <- names(loadings_c1)[loadings_c1 != 0]
  selected_symbols <- tx2sym[selected_tx]
  keep <- !is.na(selected_symbols) & selected_symbols != "-" & selected_symbols != ""
  selected_tx <- selected_tx[keep]
  selected_symbols <- selected_symbols[keep]
  our_dir_by_gene <- tapply(loadings_c1[selected_tx], selected_symbols, function(x) sign(mean(x)))

  our_symbols_clean <- clean_symbol(names(our_dir_by_gene))
  their_symbols_clean <- clean_symbol(raw_conc$Gene)

  common_genes <- intersect(our_symbols_clean, their_symbols_clean)
  cat("  Common genes (selected transcripts vs. GSE114356 DE table, after cleaning):",
      length(common_genes), "\n")
  if (length(common_genes) == 0) {
    stop("No overlapping gene symbols between selected transcripts and GSE114356 after cleaning.")
  }

  our_clean_to_original <- setNames(names(our_dir_by_gene), our_symbols_clean)
  their_clean_to_original <- setNames(raw_conc$Gene, their_symbols_clean)

  their_dir_by_gene <- setNames(sign(raw_conc[["log2(Ratio)"]]), raw_conc$Gene)
  our_dir <- our_dir_by_gene[our_clean_to_original[common_genes]]
  their_dir <- their_dir_by_gene[their_clean_to_original[common_genes]]

  agree <- our_dir == their_dir
  pct_concordant <- 100 * mean(agree, na.rm = TRUE)
  binom_p <- binom.test(sum(agree, na.rm = TRUE), sum(!is.na(agree)), p = 0.5)$p.value
  cat(sprintf("  Directional concordance: %.1f%% (chance = 50%%), n = %d genes, binomial p = %.4f\n",
              pct_concordant, sum(!is.na(agree)), binom_p))

  concordance_table <- data.frame(gene = common_genes, our_direction = our_dir,
                                   their_direction = their_dir, agree = agree)
  safe_write_csv(concordance_table, "output/tables/Table_PFBS_Step5_concordance.csv", row.names = FALSE)
  list(pct_concordant = pct_concordant, n_common = length(common_genes), binom_p = binom_p)
}, error = function(e) {
  cat("[PFBS] Step 5 skipped -- required raw file(s) not found or format mismatch.\n")
  cat("Error:", conditionMessage(e), "\n")
  NULL
})

# ==============================================================================
# SECTION 7B: STEP 5B (PFBS) -- CONCORDANCE VS. GSE114356 CONTROL-VS-16uM
# Same procedure as Step 5, against the lower-dose comparison file.
# ==============================================================================
step5b_result <- tryCatch({
  cat("\n[PFBS] Step 5b -- cross-study concordance (GSE114356, Control vs. 16uM)\n")
  conc_path_b <- resolve_path("GSE114356_Control-PFBS16uM.csv.gz")
  raw_conc_b <- fread(conc_path_b, header = TRUE, data.table = FALSE, check.names = FALSE)
  raw_conc_b <- raw_conc_b[raw_conc_b$Status == "OK" & raw_conc_b$Gene != "-" & !is.na(raw_conc_b$Gene), ]

  loadings_c1 <- final_splsda_pfbs$loadings$X[, 1]
  selected_tx <- names(loadings_c1)[loadings_c1 != 0]
  selected_symbols <- tx2sym[selected_tx]
  keep <- !is.na(selected_symbols) & selected_symbols != "-" & selected_symbols != ""
  selected_tx <- selected_tx[keep]
  selected_symbols <- selected_symbols[keep]
  our_dir_by_gene <- tapply(loadings_c1[selected_tx], selected_symbols, function(x) sign(mean(x)))

  our_symbols_clean <- clean_symbol(names(our_dir_by_gene))
  their_symbols_clean_b <- clean_symbol(raw_conc_b$Gene)

  common_genes_b <- intersect(our_symbols_clean, their_symbols_clean_b)
  cat("  Common genes (selected transcripts vs. GSE114356 Control-vs-16uM table, after cleaning):",
      length(common_genes_b), "\n")
  if (length(common_genes_b) == 0) {
    stop("No overlapping gene symbols between selected transcripts and GSE114356 (16uM) after cleaning.")
  }

  our_clean_to_original <- setNames(names(our_dir_by_gene), our_symbols_clean)
  their_clean_to_original_b <- setNames(raw_conc_b$Gene, their_symbols_clean_b)

  their_dir_by_gene_b <- setNames(sign(raw_conc_b[["log2(Ratio)"]]), raw_conc_b$Gene)
  our_dir_b <- our_dir_by_gene[our_clean_to_original[common_genes_b]]
  their_dir_b <- their_dir_by_gene_b[their_clean_to_original_b[common_genes_b]]

  agree_b <- our_dir_b == their_dir_b
  pct_concordant_b <- 100 * mean(agree_b, na.rm = TRUE)
  binom_p_b <- binom.test(sum(agree_b, na.rm = TRUE), sum(!is.na(agree_b)), p = 0.5)$p.value
  cat(sprintf("  Directional concordance: %.1f%% (chance = 50%%), n = %d genes, binomial p = %.4f\n",
              pct_concordant_b, sum(!is.na(agree_b)), binom_p_b))

  concordance_table_b <- data.frame(gene = common_genes_b, our_direction = our_dir_b,
                                     their_direction = their_dir_b, agree = agree_b)
  safe_write_csv(concordance_table_b, "output/tables/Table_PFBS_Step5b_concordance_16uM.csv", row.names = FALSE)
  list(pct_concordant = pct_concordant_b, n_common = length(common_genes_b), binom_p = binom_p_b)
}, error = function(e) {
  cat("[PFBS] Step 5b skipped -- required raw file(s) not found or format mismatch.\n")
  cat("Error:", conditionMessage(e), "\n")
  NULL
})

# ==============================================================================
# SECTION 7C: STEP 5C (PFBS) -- DIRECTIONAL CONSISTENCY VS. GSE114356'S OWN
# 16uM-VS-32uM COMPARISON (internal to that dataset, independent of 5/5b)
# ==============================================================================
step5c_result <- tryCatch({
  cat("\n[PFBS] Step 5c -- directional consistency (GSE114356, 16uM vs. 32uM)\n")
  conc_path_c <- resolve_path("GSE114356_PFBS16uM-PFBS32uM.csv.gz")
  raw_conc_c <- fread(conc_path_c, header = TRUE, data.table = FALSE, check.names = FALSE)
  raw_conc_c <- raw_conc_c[raw_conc_c$Status == "OK" & raw_conc_c$Gene != "-" & !is.na(raw_conc_c$Gene), ]

  loadings_c1 <- final_splsda_pfbs$loadings$X[, 1]
  selected_tx <- names(loadings_c1)[loadings_c1 != 0]
  selected_symbols <- tx2sym[selected_tx]
  keep <- !is.na(selected_symbols) & selected_symbols != "-" & selected_symbols != ""
  selected_tx <- selected_tx[keep]
  selected_symbols <- selected_symbols[keep]
  our_dir_by_gene <- tapply(loadings_c1[selected_tx], selected_symbols, function(x) sign(mean(x)))

  our_symbols_clean <- clean_symbol(names(our_dir_by_gene))
  their_symbols_clean_c <- clean_symbol(raw_conc_c$Gene)

  common_genes_c <- intersect(our_symbols_clean, their_symbols_clean_c)
  cat("  Common genes (selected transcripts vs. GSE114356 16uM-vs-32uM table, after cleaning):",
      length(common_genes_c), "\n")
  if (length(common_genes_c) == 0) {
    stop("No overlapping gene symbols between selected transcripts and GSE114356 (16-32uM) after cleaning.")
  }

  our_clean_to_original <- setNames(names(our_dir_by_gene), our_symbols_clean)
  their_clean_to_original_c <- setNames(raw_conc_c$Gene, their_symbols_clean_c)

  their_dir_by_gene_c <- setNames(sign(raw_conc_c[["log2(Ratio)"]]), raw_conc_c$Gene)
  our_dir_c <- our_dir_by_gene[our_clean_to_original[common_genes_c]]
  their_dir_c <- their_dir_by_gene_c[their_clean_to_original_c[common_genes_c]]

  agree_c <- our_dir_c == their_dir_c
  pct_concordant_c <- 100 * mean(agree_c, na.rm = TRUE)
  binom_p_c <- binom.test(sum(agree_c, na.rm = TRUE), sum(!is.na(agree_c)), p = 0.5)$p.value
  cat(sprintf("  Directional concordance: %.1f%% (chance = 50%%), n = %d genes, binomial p = %.4f\n",
              pct_concordant_c, sum(!is.na(agree_c)), binom_p_c))

  concordance_table_c <- data.frame(gene = common_genes_c, our_direction = our_dir_c,
                                     their_direction = their_dir_c, agree = agree_c)
  safe_write_csv(concordance_table_c, "output/tables/Table_PFBS_Step5c_concordance_16v32uM.csv", row.names = FALSE)
  list(pct_concordant = pct_concordant_c, n_common = length(common_genes_c), binom_p = binom_p_c)
}, error = function(e) {
  cat("[PFBS] Step 5c skipped -- required raw file(s) not found or format mismatch.\n")
  cat("Error:", conditionMessage(e), "\n")
  NULL
})

# ==============================================================================
# SECTION 8: PARALLEL UNIVARIATE ARM (PFBS) -- F-TEST + DOSE-TREND + BMD,
# FDR AND BONFERRONI
# ==============================================================================
run_univariate_arm <- function(X, group_factor, dose_numeric, tag, bmd_top_n = 50, fdr_thresh = 0.05) {
  cat(sprintf("\n[%s] Parallel univariate arm: F-test + dose-trend test\n", tag))

  design_f <- model.matrix(~group_factor)
  fit_f <- eBayes(lmFit(t(X), design_f))
  f_pvals <- topTable(fit_f, coef = 2:ncol(design_f), number = Inf, sort.by = "none")$P.Value
  f_table <- data.frame(transcript = colnames(X), P.Value = f_pvals,
                         adj.P.Val = p.adjust(f_pvals, method = "BH"))
  design_t <- model.matrix(~dose_numeric)
  fit_t <- eBayes(lmFit(t(X), design_t))
  t_table <- data.frame(transcript = colnames(X), t = fit_t$t[, 2], P.Value = fit_t$p.value[, 2],
                         adj.P.Val = p.adjust(fit_t$p.value[, 2], method = "BH"))
  n_tests <- ncol(X)
  alpha_bonf <- 0.05 / n_tests
  sig_f_fdr <- f_table$transcript[f_table$adj.P.Val < fdr_thresh]
  sig_t_fdr <- t_table$transcript[t_table$adj.P.Val < fdr_thresh]
  sig_f_bonf <- f_table$transcript[f_table$P.Value < alpha_bonf]
  sig_t_bonf <- t_table$transcript[t_table$P.Value < alpha_bonf]
  combined_fdr <- union(sig_f_fdr, sig_t_fdr)
  combined_bonf <- union(sig_f_bonf, sig_t_bonf)
  summary_table <- data.frame(
    test = c("Overall F-test", "Dose-trend test", "Combined (union)"),
    n_tested = n_tests,
    FDR_0.05 = c(length(sig_f_fdr), length(sig_t_fdr), length(combined_fdr)),
    Bonferroni = c(length(sig_f_bonf), length(sig_t_bonf), length(combined_bonf))
  )
  print(summary_table, row.names = FALSE)
  safe_write_csv(f_table, sprintf("output/tables/Table_%s_F_test_full.csv", tag), row.names = FALSE)
  safe_write_csv(t_table, sprintf("output/tables/Table_%s_dose_trend_full.csv", tag), row.names = FALSE)
  safe_write_csv(summary_table, sprintf("output/tables/Table_%s_FDR_vs_Bonferroni.csv", tag), row.names = FALSE)

  top_ids <- f_table$transcript[order(f_table$P.Value)][seq_len(min(bmd_top_n, n_tests))]
  n_converged <- 0
  for (id in top_ids) {
    fit_ok <- tryCatch({ drm(X[, id] ~ dose_numeric, fct = LL.4()); TRUE },
                        error = function(e) FALSE, warning = function(w) FALSE)
    if (isTRUE(fit_ok)) n_converged <- n_converged + 1
  }
  cat(sprintf("  BMD curves converged for %d/%d top transcripts (%.0f%%)\n",
              n_converged, length(top_ids), 100 * n_converged / length(top_ids)))
  bmd_summary <- data.frame(dataset = tag, n_converged = n_converged, n_tested = length(top_ids),
                             pct_converged = round(100 * n_converged / length(top_ids), 1))
  safe_write_csv(bmd_summary, sprintf("output/tables/Table_%s_BMD_convergence.csv", tag), row.names = FALSE)

  list(f_table = f_table, t_table = t_table, fit_f = fit_f, summary_table = summary_table,
       n_bmd_converged = n_converged, n_bmd_tested = length(top_ids))
}

univariate_pfbs <- run_univariate_arm(X1, Y1, dose_num_pfbs, tag = "PFBS", bmd_top_n = 50)

# ==============================================================================
# SECTION 9: SECTION 2.3 POST HOC LAYER (PFBS) -- BOOTSTRAP CI + POWER/MDE
# ==============================================================================
bootstrap_accuracy_ci <- function(loocv_table, tag, n_boot = 10000, pred_col = "predicted_en") {
  correct <- as.integer(loocv_table$true == loocv_table[[pred_col]])
  b <- with_seed(125, boot(data = correct, statistic = function(d, idx) mean(d[idx]), R = n_boot))
  ci_boot <- quantile(b$t, c(0.025, 0.975))
  ci_exact <- binom.test(sum(correct), length(correct))$conf.int
  cat(sprintf("\n[%s] Observed=%.3f | Bootstrap 95%% CI [%.3f, %.3f] | Exact 95%% CI [%.3f, %.3f]\n",
              tag, mean(correct), ci_boot[1], ci_boot[2], ci_exact[1], ci_exact[2]))
  list(observed = mean(correct), ci_boot = ci_boot, ci_exact = ci_exact, boot_draws = as.vector(b$t))
}

mde_anova <- function(k, n_per_group, alpha, power = 0.8) {
  df1 <- k - 1; df2 <- k * n_per_group - k
  if (df1 <= 0 || df2 <= 0) return(NA_real_)
  F_crit <- qf(1 - alpha, df1, df2)
  if (!is.finite(F_crit) || is.na(F_crit)) return(NA_real_)
  target <- 1 - power
  tryCatch({
    lambda <- uniroot(function(lam) {
      p_val <- tryCatch(pf(F_crit, df1, df2, ncp = lam), error = function(e) NA_real_)
      if (is.na(p_val)) return(1)
      p_val - target
    }, interval = c(1e-10, 1e6), extendInt = "yes")$root
    sqrt(lambda / (n_per_group * k))
  }, error = function(e) NA_real_)
}

req_n_anova <- function(k, f, alpha, power = 0.8, n_max = 500) {
  if (is.na(f) || !is.finite(f) || f < 1e-10) return(NA_integer_)
  for (n in 2:n_max) {
    df1 <- k - 1; df2 <- k * n - k
    if (df1 <= 0 || df2 <= 0) next
    F_crit <- qf(1 - alpha, df1, df2)
    if (!is.finite(F_crit) || is.na(F_crit)) next
    lambda <- n * k * f^2
    power_est <- tryCatch(1 - pf(F_crit, df1, df2, ncp = lambda), error = function(e) NA_real_)
    if (!is.na(power_est) && power_est >= power) return(n)
  }
  NA_integer_
}

mde_regression <- function(n_total, alpha, power = 0.8) {
  df1 <- 1; df2 <- n_total - 2
  if (df2 <= 0) return(NA_real_)
  F_crit <- qf(1 - alpha, df1, df2)
  if (!is.finite(F_crit) || is.na(F_crit)) return(NA_real_)
  target <- 1 - power
  tryCatch({
    lambda <- uniroot(function(lam) {
      p_val <- tryCatch(pf(F_crit, df1, df2, ncp = lam), error = function(e) NA_real_)
      if (is.na(p_val)) return(1)
      p_val - target
    }, interval = c(1e-10, 1e6), extendInt = "yes")$root
    lambda / n_total
  }, error = function(e) NA_real_)
}

req_n_regression <- function(f2, alpha, power = 0.8, n_max = 500) {
  if (is.na(f2) || !is.finite(f2) || f2 < 1e-10) return(NA_integer_)
  for (n in 3:n_max) {
    df1 <- 1; df2 <- n - 2
    F_crit <- qf(1 - alpha, df1, df2)
    if (!is.finite(F_crit) || is.na(F_crit)) next
    lambda <- n * f2
    power_est <- tryCatch(1 - pf(F_crit, df1, df2, ncp = lambda), error = function(e) NA_real_)
    if (!is.na(power_est) && power_est >= power) return(n)
  }
  NA_integer_
}

power_anova_table <- function(fit_f, k, n_per_group, tag) {

  tt <- topTable(fit_f, coef = 2:ncol(fit_f$design), number = Inf, sort.by = "none")
  n_tests <- nrow(tt)
  alpha_nom <- 0.05
  alpha_bonf <- 0.05 / n_tests
  sig <- tt$P.Value < alpha_nom
  df1 <- k - 1
  df2 <- k * n_per_group - k
  if (sum(sig, na.rm = TRUE) == 0 || df2 <= 0 || df1 <= 0) {
    return(data.frame(dataset = tag, test = "ANOVA F-test", n_total = n_per_group * k,
                       n_tests = n_tests, median_effect = NA_real_, mde_nominal = NA_real_,
                       mde_bonferroni = NA_real_, required_n_bonferroni = NA_integer_,
                       stringsAsFactors = FALSE))
  }
  eta2 <- (df1 * tt$F) / (df1 * tt$F + df2)
  f <- sqrt(eta2 / (1 - eta2))
  f_med <- median(f[sig], na.rm = TRUE)
  mde_nom <- tryCatch(mde_anova(k, n_per_group, alpha_nom), error = function(e) NA_real_)
  mde_bonf <- tryCatch(mde_anova(k, n_per_group, alpha_bonf), error = function(e) NA_real_)
  req_n <- tryCatch(req_n_anova(k, f_med, alpha_bonf), error = function(e) NA_integer_)
  cat(sprintf("\n[%s] Power/MDE (n=%d total, %d tests): median f=%.3f, MDE(Bonf)=%.3f, req.n(Bonf)=%s\n",
              tag, n_per_group * k, n_tests, f_med, mde_bonf, if (is.na(req_n)) "NA" else req_n))
  data.frame(dataset = tag, test = "ANOVA F-test", n_total = n_per_group * k, n_tests = n_tests,
             median_effect = round(f_med, 3), mde_nominal = round(mde_nom, 3),
             mde_bonferroni = round(mde_bonf, 3), required_n_bonferroni = req_n,
             stringsAsFactors = FALSE)
}

power_regression_table <- function(fit_t, n_total, tag) {
  n_tests <- nrow(fit_t)
  alpha_nom <- 0.05
  alpha_bonf <- 0.05 / n_tests
  t_obs <- fit_t$t[, 2]
  sig <- fit_t$p.value[, 2] < alpha_nom
  df <- n_total - 2
  if (sum(sig, na.rm = TRUE) == 0 || df <= 0) {
    return(data.frame(dataset = tag, test = "Dose-trend regression", n_total = n_total,
                       n_tests = n_tests, median_effect = NA_real_, mde_nominal = NA_real_,
                       mde_bonferroni = NA_real_, required_n_bonferroni = NA_integer_,
                       stringsAsFactors = FALSE))
  }
  f2 <- t_obs^2 / df
  f2_med <- median(f2[sig], na.rm = TRUE)
  mde_nom <- tryCatch(mde_regression(n_total, alpha_nom), error = function(e) NA_real_)
  mde_bonf <- tryCatch(mde_regression(n_total, alpha_bonf), error = function(e) NA_real_)
  req_n <- tryCatch(req_n_regression(f2_med, alpha_bonf), error = function(e) NA_integer_)
  cat(sprintf("\n[%s] Power/MDE (n=%d total, %d tests): median f2=%.3f, MDE(Bonf)=%.3f, req.n(Bonf)=%s\n",
              tag, n_total, n_tests, f2_med, mde_bonf, if (is.na(req_n)) "NA" else req_n))
  data.frame(dataset = tag, test = "Dose-trend regression", n_total = n_total, n_tests = n_tests,
             median_effect = round(f2_med, 3), mde_nominal = round(mde_nom, 3),
             mde_bonferroni = round(mde_bonf, 3), required_n_bonferroni = req_n,
             stringsAsFactors = FALSE)
}

boot_pfbs  <- bootstrap_accuracy_ci(loocv_pfbs_table, tag = "PFBS")
power_pfbs <- power_anova_table(univariate_pfbs$fit_f, k = 4, n_per_group = 3, tag = "PFBS")

# ==============================================================================
# SECTION 10: BASELINE PCA + sPLS-DA TUNING (GSE319292)
# ==============================================================================
cat("\n[GSE319292] PCA + sPLS-DA tuning\n")
pca_gse <- pca(X2, ncomp = 5, center = TRUE, scale = TRUE)
safe_pdf("output/figures/GSE319292_PCA_screeplot.pdf", width = 6, height = 5)
setup_plot_theme()
plot(pca_gse, main = "")
dev.off()

list_keepX_gse <- c(seq(10, 100, 10), seq(120, 300, 20))
tune_gse <- with_seed(125, tune.splsda(X2, Y2, ncomp = 3, validation = "Mfold", folds = 4,
                                        nrepeat = NREPEAT_GSE, dist = "max.dist", measure = "BER",
                                        test.keepX = list_keepX_gse, progressBar = TRUE))
cat("  Tuner's own choice -> ncomp =", tune_gse$choice.ncomp$ncomp,
    "| keepX =", paste(tune_gse$choice.keepX[seq_len(tune_gse$choice.ncomp$ncomp)], collapse = "/"), "\n")
safe_pdf("output/figures/GSE319292_BER_vs_features.pdf", width = 8, height = 5.5)
setup_plot_theme()
plot(tune_gse)
dev.off()

# ==============================================================================
# SECTION 11: STEP 1 (GSE319292) -- TUNER-ONLY VS. AUTHOR-SELECTED
# ==============================================================================
cat("\n[GSE319292] Step 1 -- tuner's own choice vs. author-selected configuration\n")
tuner_ncomp_gse <- tune_gse$choice.ncomp$ncomp
tuner_keepX_gse <- tune_gse$choice.keepX[seq_len(tuner_ncomp_gse)]

confirmed_gse <- fit_and_score_splsda(X2, Y2, CONFIRMED_NCOMP_GSE, CONFIRMED_KEEPX_GSE, 4, NREPEAT_GSE, "author-selected")
tuneronly_gse <- fit_and_score_splsda(X2, Y2, tuner_ncomp_gse, tuner_keepX_gse, 4, NREPEAT_GSE, "tuner-only (zero override)")

step1_gse_table <- data.frame(
  model = c("Author-selected (confirmed)", "Tuner-only (zero override)"),
  ncomp = c(confirmed_gse$ncomp, tuneronly_gse$ncomp),
  keepX = c(paste(confirmed_gse$keepX, collapse = "/"), paste(tuneronly_gse$keepX, collapse = "/")),
  BER = round(c(confirmed_gse$ber, tuneronly_gse$ber), 4),
  accuracy_pct = round(c(confirmed_gse$acc, tuneronly_gse$acc) * 100, 1)
)
print(step1_gse_table, row.names = FALSE)
safe_write_csv(step1_gse_table, "output/tables/Table2_GSE319292_tuner_vs_confirmed.csv", row.names = FALSE)

# ==============================================================================
# SECTION 12: STEP 2 + STEP 3 (GSE319292) -- NESTED LOOCV, PERMUTATION TEST
# ==============================================================================
cat("\n[GSE319292] Step 2 -- nested LOOCV, independent algorithm (elastic net + RF)\n")
obs_gse <- nested_loocv_once(X2, Y2, top_n = 100)
cat(sprintf("  Elastic-net accuracy: %.3f | Random-forest accuracy: %.3f\n", obs_gse$acc_en, obs_gse$acc_rf))
loocv_gse_table <- data.frame(sample = rownames(X2), true = as.character(Y2),
                               predicted_en = obs_gse$pred_en, predicted_rf = obs_gse$pred_rf)
safe_write_csv(loocv_gse_table, "output/tables/Table_GSE319292_Step2_LOOCV_predictions.csv", row.names = FALSE)

cat("\n[GSE319292] Step 3 -- label-permutation test (1000 shuffles)\n")
n_perm_gse <- 1000
perm_acc_gse <- numeric(n_perm_gse)
pb_gse <- txtProgressBar(min = 0, max = n_perm_gse, style = 3)
for (p in seq_len(n_perm_gse)) {
  y_perm <- with_seed(3000 + p, sample(Y2))
  perm_acc_gse[p] <- nested_loocv_once(X2, y_perm, top_n = 100)$acc_en
  setTxtProgressBar(pb_gse, p)
}
close(pb_gse)

# Permutation p-value (Phipson & Smyth 2010, p_u estimator):
# p = (1 + b)/(1 + B), b = # shuffles with accuracy >= observed, B = 1000 shuffles.
# Minimum resolvable p = 1/(B+1) = 1/1001 ≈ 0.0010.
p_value_gse <- (sum(perm_acc_gse >= obs_gse$acc_en) + 1) / (n_perm_gse + 1)
cat(sprintf("  Permutation-null mean: %.3f | empirical p = %.4f\n", mean(perm_acc_gse), p_value_gse))
perm_summary_gse <- data.frame(dataset = "GSE319292", n_shuffles = n_perm_gse,
                                observed_acc_en = obs_gse$acc_en, null_mean = mean(perm_acc_gse),
                                empirical_p = p_value_gse)
safe_write_csv(perm_summary_gse, "output/tables/Table_GSE319292_Step3_permutation_summary.csv", row.names = FALSE)

# ==============================================================================
# SECTION 13: PARALLEL UNIVARIATE ARM (GSE319292) -- OVERALL + ARSENIC/URANIUM
# TREND TESTS, FDR AND BONFERRONI
# ==============================================================================
univariate_gse <- run_univariate_arm(X2, Y2, dose_num_gse, tag = "GSE319292_overall", bmd_top_n = 50)
power_gse <- power_anova_table(univariate_gse$fit_f, k = 6, n_per_group = 4, tag = "GSE319292")

is_arsenic_axis <- Y2 %in% c("Veh", "AsL", "AsH")
arsenic_dose <- c(Veh = 0, AsL = 1, AsH = 10)[as.character(Y2[is_arsenic_axis])]
fit_as <- eBayes(lmFit(t(X2[is_arsenic_axis, ]), model.matrix(~arsenic_dose)))
t_table_as <- data.frame(transcript = colnames(X2), t = fit_as$t[, 2], P.Value = fit_as$p.value[, 2],
                          adj.P.Val = p.adjust(fit_as$p.value[, 2], method = "BH"))
safe_write_csv(t_table_as, "output/tables/Table_GSE319292_arsenic_trend_full.csv", row.names = FALSE)
power_as <- power_regression_table(fit_as, n_total = sum(is_arsenic_axis), tag = "GSE319292_arsenic")

is_uranium_axis <- Y2 %in% c("Veh", "UL", "UH")
uranium_dose <- c(Veh = 0, UL = 30, UH = 300)[as.character(Y2[is_uranium_axis])]
fit_u <- eBayes(lmFit(t(X2[is_uranium_axis, ]), model.matrix(~uranium_dose)))
t_table_u <- data.frame(transcript = colnames(X2), t = fit_u$t[, 2], P.Value = fit_u$p.value[, 2],
                         adj.P.Val = p.adjust(fit_u$p.value[, 2], method = "BH"))
safe_write_csv(t_table_u, "output/tables/Table_GSE319292_uranium_trend_full.csv", row.names = FALSE)
power_u <- power_regression_table(fit_u, n_total = sum(is_uranium_axis), tag = "GSE319292_uranium")

summary_as <- data.frame(test = "Arsenic trend", n_tested = nrow(t_table_as),
                          FDR_0.05 = sum(t_table_as$adj.P.Val < 0.05),
                          Bonferroni = sum(t_table_as$P.Value < 0.05 / nrow(t_table_as)))
summary_u <- data.frame(test = "Uranium trend", n_tested = nrow(t_table_u),
                         FDR_0.05 = sum(t_table_u$adj.P.Val < 0.05),
                         Bonferroni = sum(t_table_u$P.Value < 0.05 / nrow(t_table_u)))

# ==============================================================================
# SECTION 14: SECTION 2.3 POST HOC LAYER (GSE319292) -- BOOTSTRAP CI
# GSE319292 has no Step 4/5: it replicates the workflow only.
# ==============================================================================
boot_gse <- bootstrap_accuracy_ci(loocv_gse_table, tag = "GSE319292")

# ==============================================================================
# SECTION 15: FINAL SUMMARY TABLES (mirrors manuscript Tables 1-5)
# ==============================================================================
cat("\n-- Table 3: bootstrap and exact confidence intervals on nested-LOOCV accuracy --\n")
table3_bootstrap <- data.frame(
  dataset = c("PFBS (GSE228670)", "GSE319292 replication"),
  observed_accuracy = round(c(boot_pfbs$observed, boot_gse$observed), 3),
  boot_ci_lower = round(c(boot_pfbs$ci_boot[1], boot_gse$ci_boot[1]), 3),
  boot_ci_upper = round(c(boot_pfbs$ci_boot[2], boot_gse$ci_boot[2]), 3),
  exact_ci_lower = round(c(boot_pfbs$ci_exact[1], boot_gse$ci_exact[1]), 3),
  exact_ci_upper = round(c(boot_pfbs$ci_exact[2], boot_gse$ci_exact[2]), 3)
)
print(table3_bootstrap, row.names = FALSE)
safe_write_csv(table3_bootstrap, "output/tables/Table3_bootstrap_CI.csv", row.names = FALSE)

cat("\n-- Table 4: power / minimum detectable effect --\n")
table4_power <- rbind(power_pfbs, power_gse, power_as, power_u)
print(table4_power, row.names = FALSE)
safe_write_csv(table4_power, "output/tables/Table4_power_MDE.csv", row.names = FALSE)

cat("\n-- Table 5: univariate significance, FDR vs. Bonferroni --\n")
table5_univariate <- rbind(
  cbind(dataset = "PFBS", univariate_pfbs$summary_table),
  cbind(dataset = "GSE319292", univariate_gse$summary_table),
  cbind(dataset = "GSE319292", summary_as),
  cbind(dataset = "GSE319292", summary_u)
)
print(table5_univariate, row.names = FALSE)
safe_write_csv(table5_univariate, "output/tables/Table5_FDR_vs_Bonferroni.csv", row.names = FALSE)

cat("\n-- Table 5b: cross-study concordance across all three GSE114356 comparisons --\n")
table5b_concordance <- rbind(
  data.frame(comparison = "Control vs. 16uM",
             n_common = if (!is.null(step5b_result)) step5b_result$n_common else NA_integer_,
             pct_concordant = if (!is.null(step5b_result)) round(step5b_result$pct_concordant, 1) else NA_real_,
             binom_p = if (!is.null(step5b_result)) round(step5b_result$binom_p, 4) else NA_real_),
  data.frame(comparison = "Control vs. 32uM",
             n_common = if (!is.null(step5_result)) step5_result$n_common else NA_integer_,
             pct_concordant = if (!is.null(step5_result)) round(step5_result$pct_concordant, 1) else NA_real_,
             binom_p = if (!is.null(step5_result)) round(step5_result$binom_p, 4) else NA_real_),
  data.frame(comparison = "16uM vs. 32uM (within GSE114356)",
             n_common = if (!is.null(step5c_result)) step5c_result$n_common else NA_integer_,
             pct_concordant = if (!is.null(step5c_result)) round(step5c_result$pct_concordant, 1) else NA_real_,
             binom_p = if (!is.null(step5c_result)) round(step5c_result$binom_p, 4) else NA_real_)
)
print(table5b_concordance, row.names = FALSE)
safe_write_csv(table5b_concordance, "output/tables/Table5b_GSE114356_concordance_summary.csv", row.names = FALSE)

# ==============================================================================
# SECTION 16: FIGURES (consolidated, after all results are computed)
# ==============================================================================
safe_pdf("output/figures/PFBS_nrepeat_stabilization.pdf", width = 6.5, height = 5)
plot_nrepeat_stabilization(stab_pfbs$table, NREPEAT_PFBS, STABILITY_TOL,
                            "PFBS: nrepeat stabilization check")
dev.off()

safe_pdf("output/figures/GSE319292_nrepeat_stabilization.pdf", width = 6.5, height = 5)
plot_nrepeat_stabilization(stab_gse$table, NREPEAT_GSE, STABILITY_TOL,
                            "GSE319292: nrepeat stabilization check")
dev.off()

safe_pdf("output/figures/PFBS_accuracy_comparison.pdf", width = 8.5, height = 5)
plot_accuracy_comparison(
  labels = c("Naive\nresubstitution", "M-fold CV\n(confirmed)", "M-fold CV\n(tuner-only)",
             "Nested LOOCV\n(elastic net)", "Nested LOOCV\n(random forest)"),
  accs = c(naive_acc_pfbs, confirmed_pfbs$acc, tuneronly_pfbs$acc, obs_pfbs$acc_en, obs_pfbs$acc_rf) * 100,
  bers = c(naive_ber_pfbs, confirmed_pfbs$ber, tuneronly_pfbs$ber,
           ber_from_pred(obs_pfbs$pred_en, Y1), ber_from_pred(obs_pfbs$pred_rf, Y1)),
  colors = c(COLOR_SECONDARY, COLOR_PRIMARY, COLOR_PRIMARY, COLOR_ACCENT, COLOR_ACCENT),
  chance_rate = 0.25, title_txt = "PFBS: apparent vs. honestly evaluated accuracy")
dev.off()

safe_pdf("output/figures/PFBS_confusion_naive.pdf", width = 5.5, height = 5)
plot_confusion_matrix(naive_cm_pfbs, "PFBS: naive resubstitution",
                       sprintf("Accuracy = %.3f (n=12)", naive_acc_pfbs))
dev.off()

safe_pdf("output/figures/PFBS_confusion_nested_en.pdf", width = 5.5, height = 5)
cm_nested_en_pfbs <- table(Predicted = loocv_pfbs_table$predicted_en, Actual = loocv_pfbs_table$true)
plot_confusion_matrix(cm_nested_en_pfbs, "PFBS: nested-LOOCV confusion matrix (elastic net)",
                       sprintf("Accuracy = %.3f (n=12)", obs_pfbs$acc_en))
dev.off()

safe_pdf("output/figures/PFBS_confusion_nested_rf.pdf", width = 5.5, height = 5)
cm_nested_rf_pfbs <- table(Predicted = loocv_pfbs_table$predicted_rf, Actual = loocv_pfbs_table$true)
plot_confusion_matrix(cm_nested_rf_pfbs, "PFBS: nested-LOOCV confusion matrix (random forest)",
                       sprintf("Accuracy = %.3f (n=12)", obs_pfbs$acc_rf))
dev.off()

safe_pdf("output/figures/PFBS_permutation_null.pdf", width = 7, height = 5.5)
setup_plot_theme()

.n_orig_pfbs_perm <- nrow(loocv_pfbs_table)
.breaks_perm_pfbs <- seq(-0.5 / .n_orig_pfbs_perm, 1 + 0.5 / .n_orig_pfbs_perm, by = 1 / .n_orig_pfbs_perm)
h_pfbs <- hist(perm_acc_pfbs, breaks = .breaks_perm_pfbs, plot = FALSE)
plot(h_pfbs, col = COLOR_MUTED, border = "white",
     main = "PFBS: permutation null (1000 shuffles)",
     xlab = "Nested-LOOCV accuracy (elastic net)", ylab = "Count",
     xlim = range(c(h_pfbs$breaks, obs_pfbs$acc_en * 1.05)))
abline(v = obs_pfbs$acc_en, col = COLOR_ACCENT, lwd = 2.5)
text(obs_pfbs$acc_en, max(h_pfbs$counts) * 0.95, "observed", col = COLOR_ACCENT, pos = 4, cex = 0.9, font = 2)
mtext(sprintf("Observed accuracy = %.3f, empirical p = %.4f", obs_pfbs$acc_en, p_value_pfbs),
      side = 3, line = 0.4, cex = 0.85, col = "grey40")
dev.off()

safe_pdf("output/figures/PFBS_bootstrap_accuracy.pdf", width = 6, height = 5)
setup_plot_theme()
.n_orig_pfbs <- nrow(loocv_pfbs_table)
.breaks_pfbs <- seq(-0.5 / .n_orig_pfbs, 1 + 0.5 / .n_orig_pfbs, by = 1 / .n_orig_pfbs)
h_boot_pfbs <- hist(boot_pfbs$boot_draws, breaks = .breaks_pfbs, plot = FALSE)
plot(h_boot_pfbs, col = COLOR_MUTED, border = "white",
     main = "PFBS: bootstrap distribution of accuracy", xlab = "Nested-LOOCV accuracy", ylab = "Count")
abline(v = boot_pfbs$ci_boot, col = COLOR_ACCENT, lwd = 2)
mtext(sprintf("Bootstrap 95%% CI [%.3f, %.3f] | Exact 95%% CI [%.3f, %.3f]", boot_pfbs$ci_boot[1], boot_pfbs$ci_boot[2], boot_pfbs$ci_exact[1], boot_pfbs$ci_exact[2]),
      side = 3, line = 0.4, cex = 0.85, col = "grey40")
dev.off()

safe_pdf("output/figures/PFBS_FDR_vs_Bonferroni.pdf", width = 8, height = 5)
plot_fdr_bonferroni(univariate_pfbs$summary_table, "PFBS: significance, FDR vs. Bonferroni",
                     sprintf("%s tested", format(45627, big.mark = ",")))
dev.off()

safe_pdf("output/figures/PFBS_BMD_convergence.pdf", width = 5.5, height = 5)
plot_bmd_convergence(univariate_pfbs$n_bmd_converged, univariate_pfbs$n_bmd_tested,
                      "PFBS: BMD (LL.4) curve convergence")
dev.off()

if (!is.null(step4_result)) {
  safe_pdf("output/figures/PFBS_Step4_external.pdf", width = 6, height = 4.5)
  setup_plot_theme()
  all_classes_pfbs <- levels(Y1)
  freq_by_class <- setNames(rep(0, length(all_classes_pfbs)), all_classes_pfbs)
  pred_df <- as.data.frame(step4_result$pred_table)
  freq_by_class[as.character(pred_df$Predicted)] <- pred_df$Freq
  bp <- barplot(freq_by_class, col = ifelse(freq_by_class > 0, COLOR_SECONDARY, COLOR_MUTED),
                border = NA, ylim = c(0, max(freq_by_class) * 1.25),
                ylab = "External samples", main = "PFBS: Step 4 external validation (GSE263667/FBSA)")
  text(bp, freq_by_class, freq_by_class, pos = 3, cex = 0.9, xpd = TRUE)
  dev.off()
}

if (!is.null(step5_result)) {
  safe_pdf("output/figures/PFBS_Step5_concordance.pdf", width = 6, height = 4.5)
  setup_plot_theme()
  agree_n <- round(step5_result$pct_concordant / 100 * step5_result$n_common)
  discordant_n <- step5_result$n_common - agree_n
  vals <- c(agree_n, discordant_n)
  bp <- barplot(vals, names.arg = c("Concordant", "Discordant"),
                col = c(COLOR_PRIMARY, COLOR_MUTED), border = NA,
                ylim = c(0, step5_result$n_common * 0.75),
                ylab = "Genes", main = "PFBS: Step 5a directional concordance vs. GSE114356 (Control vs. 32uM)")
  abline(h = step5_result$n_common / 2, lty = 2, col = "grey50")
  text(max(bp) + 0.4, step5_result$n_common / 2, "chance = 50%", col = "grey50", cex = 0.8,
       adj = c(1, -0.6), xpd = TRUE)
  text(bp, vals, sprintf("%d (%.1f%%)", vals, 100 * vals / step5_result$n_common), pos = 3, cex = 0.85, xpd = TRUE)
  mtext(sprintf("n = %d matched genes, binomial p = %.4f", step5_result$n_common, step5_result$binom_p),
        side = 3, line = 0.4, cex = 0.85, col = "grey40")
  dev.off()
}

if (!is.null(step5b_result) || !is.null(step5c_result)) {
  safe_pdf("output/figures/PFBS_Step5_concordance_all_comparisons.pdf", width = 7.5, height = 5)
  setup_plot_theme()
  comp_labels <- c("Control vs.\n16uM", "Control vs.\n32uM", "16uM vs.\n32uM\n(within GSE114356)")
  comp_pct <- c(if (!is.null(step5b_result)) step5b_result$pct_concordant else NA,
                if (!is.null(step5_result)) step5_result$pct_concordant else NA,
                if (!is.null(step5c_result)) step5c_result$pct_concordant else NA)
  comp_n <- c(if (!is.null(step5b_result)) step5b_result$n_common else NA,
              if (!is.null(step5_result)) step5_result$n_common else NA,
              if (!is.null(step5c_result)) step5c_result$n_common else NA)
  bp2 <- barplot(comp_pct, names.arg = comp_labels, col = COLOR_PRIMARY, border = NA,
                 ylim = c(0, 100), ylab = "Directional concordance (%)",
                 main = "PFBS: directional concordance across all GSE114356 comparisons", cex.names = 0.8)
  abline(h = 50, lty = 2, col = "grey50")
  text(max(bp2) + 0.5, 50, "chance = 50%", col = "grey50", cex = 0.8, adj = c(1, -0.6), xpd = TRUE)
  text(bp2, comp_pct, sprintf("%.1f%%\n(n=%d)", comp_pct, comp_n), pos = 3, cex = 0.8, xpd = TRUE)
  dev.off()
}

safe_pdf("output/figures/GSE319292_accuracy_comparison.pdf", width = 8.5, height = 5)
plot_accuracy_comparison(
  labels = c("M-fold CV\n(confirmed)", "M-fold CV\n(tuner-only)",
             "Nested LOOCV\n(elastic net)", "Nested LOOCV\n(random forest)"),
  accs = c(confirmed_gse$acc, tuneronly_gse$acc, obs_gse$acc_en, obs_gse$acc_rf) * 100,
  bers = c(confirmed_gse$ber, tuneronly_gse$ber,
           ber_from_pred(obs_gse$pred_en, Y2), ber_from_pred(obs_gse$pred_rf, Y2)),
  colors = c(COLOR_PRIMARY, COLOR_PRIMARY, COLOR_ACCENT, COLOR_ACCENT),
  chance_rate = 1 / 6, title_txt = "GSE319292: apparent vs. honestly evaluated accuracy")
dev.off()

safe_pdf("output/figures/GSE319292_confusion_nested_en.pdf", width = 5.5, height = 5)
cm_nested_en_gse <- table(Predicted = loocv_gse_table$predicted_en, Actual = loocv_gse_table$true)
plot_confusion_matrix(cm_nested_en_gse, "GSE319292: nested-LOOCV confusion matrix (elastic net)",
                       sprintf("Accuracy = %.3f (n=24)", obs_gse$acc_en))
dev.off()

safe_pdf("output/figures/GSE319292_confusion_nested_rf.pdf", width = 5.5, height = 5)
cm_nested_rf_gse <- table(Predicted = loocv_gse_table$predicted_rf, Actual = loocv_gse_table$true)
plot_confusion_matrix(cm_nested_rf_gse, "GSE319292: nested-LOOCV confusion matrix (random forest)",
                       sprintf("Accuracy = %.3f (n=24)", obs_gse$acc_rf))
dev.off()

safe_pdf("output/figures/GSE319292_permutation_null.pdf", width = 7, height = 5.5)
setup_plot_theme()
.n_orig_gse_perm <- nrow(loocv_gse_table)
.breaks_perm_gse <- seq(-0.5 / .n_orig_gse_perm, 1 + 0.5 / .n_orig_gse_perm, by = 1 / .n_orig_gse_perm)
h_gse <- hist(perm_acc_gse, breaks = .breaks_perm_gse, plot = FALSE)
plot(h_gse, col = COLOR_MUTED, border = "white",
     main = "GSE319292: permutation null (1000 shuffles)",
     xlab = "Nested-LOOCV accuracy (elastic net)", ylab = "Count",
     xlim = range(c(h_gse$breaks, obs_gse$acc_en * 1.05)))
abline(v = obs_gse$acc_en, col = COLOR_ACCENT, lwd = 2.5)
text(obs_gse$acc_en, max(h_gse$counts) * 0.95, "observed", col = COLOR_ACCENT, pos = 4, cex = 0.9, font = 2)
mtext(sprintf("Observed accuracy = %.3f, empirical p = %.4f", obs_gse$acc_en, p_value_gse),
      side = 3, line = 0.4, cex = 0.85, col = "grey40")
dev.off()

safe_pdf("output/figures/GSE319292_bootstrap_accuracy.pdf", width = 6, height = 5)
setup_plot_theme()
.n_orig_gse <- nrow(loocv_gse_table)
.breaks_gse <- seq(-0.5 / .n_orig_gse, 1 + 0.5 / .n_orig_gse, by = 1 / .n_orig_gse)
h_boot_gse <- hist(boot_gse$boot_draws, breaks = .breaks_gse, plot = FALSE)
plot(h_boot_gse, col = COLOR_MUTED, border = "white",
     main = "GSE319292: bootstrap distribution of accuracy", xlab = "Nested-LOOCV accuracy", ylab = "Count")
abline(v = boot_gse$ci_boot, col = COLOR_ACCENT, lwd = 2)
mtext(sprintf("Bootstrap 95%% CI [%.3f, %.3f] | Exact 95%% CI [%.3f, %.3f]", boot_gse$ci_boot[1], boot_gse$ci_boot[2], boot_gse$ci_exact[1], boot_gse$ci_exact[2]),
      side = 3, line = 0.4, cex = 0.85, col = "grey40")
dev.off()

safe_pdf("output/figures/GSE319292_overall_FDR_vs_Bonferroni.pdf", width = 8, height = 5)
plot_fdr_bonferroni(univariate_gse$summary_table, "GSE319292: significance, FDR vs. Bonferroni",
                     sprintf("%s tested", format(19339, big.mark = ",")))
dev.off()

safe_pdf("output/figures/GSE319292_BMD_convergence.pdf", width = 5.5, height = 5)
plot_bmd_convergence(univariate_gse$n_bmd_converged, univariate_gse$n_bmd_tested,
                      "GSE319292: BMD (LL.4) curve convergence")
dev.off()

safe_pdf("output/figures/GSE319292_arsenic_vs_uranium_trend_FDR_vs_Bonferroni.pdf", width = 8, height = 5)
plot_fdr_bonferroni(rbind(summary_as, summary_u), "GSE319292: arsenic vs. uranium dose-trend significance")
dev.off()

cat("\nSection 16 figures written to output/figures/\n")

safe_sink("output/tables/session_info.txt")
on.exit(sink(), add = TRUE)
cat("=== Unified validation pipeline -- Session Info ===\n")
cat("Seed: 125\n")
cat("Stabilized nrepeat -- PFBS:", NREPEAT_PFBS, "| GSE319292:", NREPEAT_GSE, "\n\n")
print(sessionInfo())
sink()

cat(sprintf("\nglmnet's small-class-size warning ('...dangerous ground') fired %d times in\n",
            .dangerous_ground_count))
cat("total across all nested LOOCV and permutation fits -- consistent with per-fold\n")
cat("class sizes far below glmnet's own recommended minimum of 8 observations.\n")

safe_sink("output/tables/session_info.txt", append = TRUE)
cat(sprintf("\nglmnet 'dangerous ground' (class n < 8) warning count: %d\n", .dangerous_ground_count))
sink()

cat("\nAll figures written to output/figures/, all tables to output/tables/\n")
cat("Done.\n")
