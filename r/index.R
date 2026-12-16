#%%%%%%%%%%%%%%%%%%%%
# Main (Index) Script
#%%%%%%%%%%%%%%%%%%%%

# Workspace Setup --------------------------------------------------------------

source('r/r-global.path.R')
setup_script.path <- file.path(support_scripts.dir, "setup.R")

## Project Environment Setup ---------------------------------------------------
stopifnot(file.exists(setup_script.path))


source(setup_script.path, 
       catch.aborts = TRUE,
       echo = TRUE,
       spaced = TRUE,
       verbose = TRUE,
       keep.source = TRUE)

## Preparing Input Data --------------------------------------------------------
### Download the Kaggle Dataset ------------------------------------------------

stopifnot(file.exists(ds.kaggle.download.script.path))

source(ds.kaggle.download.script.path, 
       catch.aborts = TRUE,
       echo = TRUE,
       spaced = TRUE,
       verbose = TRUE,
       keep.source = TRUE)

### Prepare Training Set -------------------------------------------------------
stopifnot(file.exists(load.raw_img_dat.script.path,
                      raw_img.dat2std_bin.script.path,
                      prepare_ds.train_set.script.path))

#### Training Set: Load Raw Image Data -----------------------------------------
open_logfile(".ds.train.load-raw-image.dat")

root_dir <- img.train_root.dir
raw_img.dat.file <- train.raw_img.dat.file
stopifnot(exists("raw_img.dat.file"))

source(load.raw_img_dat.script.path, 
       catch.aborts = TRUE,
       echo = TRUE,
       spaced = TRUE,
       verbose = TRUE,
       keep.source = TRUE)

rm(root_dir)
log_close()
# *************************************************************************
# Log End Time: 2026-10-27 17:49:23.309253
# Log Elapsed Time: 0 00:41:23
# *************************************************************************

#### Training Set: Prepare Standardized Binary Image Data ----------------------
open_logfile(".ds.train.raw-dat2std-bin.array")
stopifnot(file.exists(raw_img.dat2std_bin.script.path))

##### Init ---------------------------------------------------------------------
ds.img_min.geometry <- NULL
Y.Labels <- NULL
N.classes <- NULL
std_img.side <- NULL


train.img.std_bin.ls.nested.file <- 
  file.path(train.data.dir, 
            "train.img.std_bin.ls-nested.rds")

train.img.std_bin.array.ls.file <- file.path(train.data.dir, 
                                  "train.img.std_bin.array.ls.rds")

train.img.std_bin.array.file <- file.path(train.data.dir, 
                                    "train.img.std_bin.array.rds")

img.std_bin.ls.nested.file <- train.img.std_bin.ls.nested.file
img.std_bin.array.ls.file <- train.img.std_bin.array.ls.file
img.std_bin.array.file <- train.img.std_bin.array.file

##### Run Script ---------------------------------------------------------------

source(raw_img.dat2std_bin.script.path, 
       catch.aborts = TRUE,
       echo = TRUE,
       spaced = TRUE,
       verbose = TRUE,
       keep.source = TRUE)

stopifnot(!is.null(Y.Labels),
          !is.null(ds.img_min.geometry),
          !is.null(std_img.side),
          file.exists(train.img.std_bin.array.file))

N.classes <- length(Y.Labels)

log_close()
# *************************************************************************
# Log End Time: 2026-10-27 18:15:06.159371
# Log Elapsed Time: 0 00:25:42
# *************************************************************************

#### Prepare Training Datasets -------------------------------------------------

source(prepare_ds.train_set.script.path, 
       catch.aborts = TRUE,
       echo = TRUE,
       spaced = TRUE,
       verbose = TRUE,
       keep.source = TRUE)


### Prepare Final Test Set -----------------------------------------------------
stopifnot(file.exists(load.raw_img_dat.script.path,
                      raw_img.dat2std_bin.script.path))

#### Final Test set: Load Raw Image Data ---------------------------------------
open_logfile(".ds.final-test.load-raw-image.dat")

root_dir <- img.validation_root.dir
raw_img.dat.file <- final_test.raw_img.dat.file

source(load.raw_img_dat.script.path, 
       catch.aborts = TRUE,
       echo = TRUE,
       spaced = TRUE,
       verbose = TRUE,
       keep.source = TRUE)

log_close()
# *************************************************************************
# Log End Time: 2026-10-25 14:54:10.636092
# Log Elapsed Time: 0 00:01:30
# *************************************************************************

#### Final Test set: Prepare Standardize Binary Image Data ---------------------
open_logfile(".ds.final-test.raw-dat2std-bin.array")

##### Init ---------------------------------------------------------------------

final_test.img.std_bin.ls.nested.file <- file.path(final_test.data.dir, 
                                        "final-test.img.std_bin.ls-nested.rds")

final_test.img.std_bin.array.ls.file <- file.path(final_test.data.dir, 
                                       "final-test.img.std_bin.array.ls.rds")

final_test.img.std_bin.array.file <- file.path(final_test.data.dir, 
                                               "final-test.img.std_bin.array.rds")

img.std_bin.ls.nested.file <- final_test.img.std_bin.ls.nested.file
img.std_bin.array.ls.file <- final_test.img.std_bin.array.ls.file
img.std_bin.array.file <- final_test.img.std_bin.array.file

##### Run Script ---------------------------------------------------------------

source(raw_img.dat2std_bin.script.path, 
       catch.aborts = TRUE,
       echo = TRUE,
       spaced = TRUE,
       verbose = TRUE,
       keep.source = TRUE)

stopifnot(file.exists(final_test.img.std_bin.ls.nested.file,
                      final_test.img.std_bin.array.file))

log_close()
# *************************************************************************
# Log End Time: 2026-10-27 22:16:11.091957
# Log Elapsed Time: 0 00:00:47
# *************************************************************************

# ML Models Development --------------------------------------------------------
## kNN+PCA MCC Model -----------------------------------------------------------
stopifnot(file.exists(knn_pca.tune.script.path,
                      knn_pca.retrain.best_k.script.path,
                      knn_pca.best.eval.script.path))
### Init Paths -----------------------------------------------------------------

k1_8nn_pca.model.backup.path <-
  file.path(knn_pca.data.dir, "k1-8nn+pca(0.1train-set).rds")

k_best.nn_pca.model.backup.path <-
  file.path(knn_pca.data.dir, "k_best.nn+pca.rds")

knn_pca.eval.results.backup <-
  file.path(knn_pca.data.dir, "knn+pca.eval-results.rds")

tblResults.knn_pca.backup <- 
  file.path(knn_pca.data.dir, "tblResults.knn_pca.backup.rds")

knn_pca.eval.conf.mx.img_file <- file.path(knn_pca.data.plots.dat.dir,
                                           "knn+pca-tuned.eval.confusion-matrix.png")

knn_pca.eval.plots_dat.file <- file.path(knn_pca.data.plots.dat.dir,
                                         "knn+pca-tuned.eval.plots_dat.rds")

if(!dir.exists(knn_pca.data.plots.dat.dir))
  dir.create(knn_pca.data.plots.dat.dir)

### Run Scripts ----------------------------------------------------------------

if(!file.exists(knn_pca.eval.results.backup)) {
  if(!file.exists(k_best.nn_pca.model.backup.path)) {
    if(!file.exists(k1_8nn_pca.model.backup.path)) {
      # Build & Tune the kNN+PCA MCC Model
      source(knn_pca.tune.script.path, 
             catch.aborts = TRUE,
             echo = TRUE,
             spaced = TRUE,
             verbose = TRUE,
             keep.source = TRUE)
    }
    
    # Re-Train kNN+PCA MCC Model with the Best `k` Value
    source(knn_pca.retrain.best_k.script.path, 
           catch.aborts = TRUE,
           echo = TRUE,
           spaced = TRUE,
           verbose = TRUE,
           keep.source = TRUE)
  }
  
  # Evaluate the best kNN+PCA MCC Model
  source(knn_pca.best.eval.script.path, 
         catch.aborts = TRUE,
         echo = TRUE,
         spaced = TRUE,
         verbose = TRUE,
         keep.source = TRUE)
}

### Visualization of Evaluation Results ------------------------

open_logfile(".visual.eval-results.k(best)nn+pca")

put_log("Loading Predicted Data of the Fine-Tuned kNN+PCA Model...") 
knn_pca.eval.results <- readRDS(knn_pca.eval.results.backup)
put_end_date(start)

put_log("The Predicted Data of the Fine-Tuned `kNN+PCA MCC` Model has been loaded from the following file:
%1", knn_pca.eval.results.backup)

tblResults.knn_pca <- 
  tblResults.AddRow(method = 'kNN+PCA',
                    acc_value = knn_pca.eval.results$accuracy,
                    comment = "Fine-tuned using Principal Component Analysis (PCA) 
integrated with k-Nearest Neighbors (kNN) Multiclass Classification (MCC).")

tblResults.kable(tblResults.knn_pca)

put_log("Saving Results Table for `kNN+PCA MCC` Model...")
saveRDS(tblResults.knn_pca,
        file = tblResults.knn_pca.backup)
put_log("The Results Table for `kNN+PCA MCC` Model has been saved to the following file:
%1", tblResults.knn_pca.backup)

#' Initialize the `plots.args` object containing argument values 
#' for the visualization helper functions being called in the following script 
#' about to launch:
plots.args <- init.plots_args(targets = knn_pca.eval.results$targets,
                              predicted.probabilities = knn_pca.eval.results$predicted.probs,
                              predicted.values = knn_pca.eval.results$predicted,
                              model_type = "MCC",
                              alg_name = "kNN+PCA",
                              roc.plot_title = "ROC Curves for the kNN+PCA MCC Model",
                              pca.plot_title = "Per-Class Accuracy (PCA) for the kNN+PCA MCC Model",
                              pca.export_img.file_name = "knn+pca-mcc.best.eval.pca.png",
                              pca.export_img.dir = knn_pca.data.plots.dat.dir,
                              plots_dat.file = knn_pca.eval.plots_dat.file,
                              cm.plot_title = "Confusion Matrix for the kNN+PCA MCC Model",
                              cm.export.img_file = knn_pca.eval.conf.mx.img_file,
                              cm.print.image = T)

put_log("The `plots.args` object of class `%1` has been created for use to generate 
a visual representation of the DNNB MCC model evaluation results.",
        class(plots.args))

# rm(knn_pca.eval.results)

#'Run the helper script specifically designed to visualize 
#'the MCC models evaluation results:
source(model_visualization.shared.script.path,
       catch.aborts = TRUE,
       echo = TRUE,
       spaced = TRUE,
       verbose = TRUE,
       keep.source = TRUE)

log_close()

## Random Forest (RF) MCC Model ------------------------------------------------

stopifnot(file.exists(rf_tuning.script.path,
                      rf_retraining.best_par.script.path))

### Init Paths ----------------------------------------------------------------

data.models.rf.tuning.dir <- file.path(data.models.rf.dir, "tuning")

fit_rf.fine_tuned.backup.path <- file.path(data.models.rf.tuning.dir, 
                                           "fit_rf.fine-tuned.ntree200.back.rds")

fit_rf.final.backup.path <- file.path(data.models.rf.dir, 
                                      "fit_rf.final.ntree400.back.rds")

tblResults.rf.backup <- file.path(data.models.rf.dir, 
                                      "tblResults.rf.backup.rds")


rf_tuned.eval.conf.mx.img_file <- file.path(data.models.rf.plots.dat.dir,
                                            "rf-tuned.eval.confusion-matrix.png")

rf_tuned.eval.plots_dat.file <- file.path(data.models.rf.plots.dat.dir,
                                          "rf-tuned.eval.plots_dat.rds")

if(!dir.exists(data.models.rf.tuning.dir))
  dir.create(data.models.rf.tuning.dir)

if(!dir.exists(data.models.rf.plots.dat.dir))
  dir.create(data.models.rf.plots.dat.dir)

### Run Scripts ----------------------------------------------------------------

if(!file.exists(fit_rf.final.backup.path)) {
  if(!file.exists(fit_rf.fine_tuned.backup.path)) {
    # Build & Tune the RF MCC Model
    source(rf_tuning.script.path, 
           catch.aborts = TRUE,
           echo = TRUE,
           spaced = TRUE,
           verbose = TRUE,
           keep.source = TRUE)
  }
  
  # Re-Train RF MCC Model with the Best `k` Value
  source(rf_retraining.best_par.script.path, 
         catch.aborts = TRUE,
         echo = TRUE,
         spaced = TRUE,
         verbose = TRUE,
         keep.source = TRUE)
}

### Visualization of Evaluation Results ----------------------------------------

open_logfile(".visual.eval-results.rf-final")

put_log("Loading data of the fine-tuned `RF MCC` Model by the `mtry` parameter...")
fit_rf.final <- readRDS(fit_rf.final.backup.path)

put_log("The data of the fine-tuned `RF MCC` Model, 
trained with the best `mtry` parameter value, has been loaded from the following backup file:
%1", fit_rf.final.backup.path)

put_log("The results of the fine-tuning `RF MCC` Model (after being trained with the best `mtry` parameter value
on an 80% sample of the`Training Set` dataset and tested on the remaining 20% of the `Training Set`) 
are as follows:
%1", capture.output(fit_rf.final))
put_end_date(start)
# Time difference of 6.260901 hours

plot(fit_rf.final,
     main = "Fine-tuning Results of the `RF MCC` Model by the `mtry` Parameter")

put_log("Prediction accuracy of the fine-tuned 'RF MCC' Model, 
trained with the best `mtry` parameter value, is as follows:
%1", fit_rf.final$test$accuracy)
# 0.886029854339713

stopifnot(file.exists(tblResults.knn_pca.backup))
put_log("Loading Results Table for `kNN+PCA MCC` Model...")
tblResults.knn_pca <- readRDS(tblResults.knn_pca.backup)
put_log("The Results Table for `kNN+PCA MCC` Model has been loading from the following file:
%1", tblResults.knn_pca.backup)

tblResults.rf <- tblResults.knn_pca |> tblResults.AddRow(method = "RF",
                                                         acc_value = fit_rf.final$test$accuracy,
                                                         comment = "Fine-tuned using Random Forest (RF) MCC.")
tblResults.kable(tblResults.rf)

put_log("Saving Results Table for `RF MCC` Model...")
saveRDS(tblResults.rf,
        file = tblResults.rf.backup)
put_log("The Results Table for `RF MCC` Model has been saved to the following file:
%1", tblResults.rf.backup)

#' Initialize the `plots.args` object containing argument values 
#' for the visualization helper functions being called in the following script 
#' about to launch:
plots.args <- init.plots_args(targets = fit_rf.final$test$targets,
                              predicted.probabilities = fit_rf.final$test$votes,
                              predicted.values = fit_rf.final$test$predicted,
                              model_type = "MCC",
                              alg_name = "Random Forest",
                              roc.plot_title = "ROC Curves for the RF MCC Model",
                              pca.plot_title = "Per-Class Accuracy for the RF MCC Model",
                              pca.export_img.file_name = "rf-mcc.final.eval.pca.png",
                              pca.export_img.dir = data.models.rf.plots.dat.dir,
                              plots_dat.file = rf_tuned.eval.plots_dat.file,
                              cm.plot_title = "Confusion Matrix for the RF MCC Model",
                              cm.export.img_file = rf_tuned.eval.conf.mx.img_file,
                              cm.print.image = T)

put_log("The `plots.args` object of class `%1` has been created for use to generate 
a visual representation of the DNNB MCC model evaluation results.",
        class(plots.args))

# rm(fit_rf.final)

#'Run the helper script specifically designed to visualize 
#'the MCC models evaluation results:
source(model_visualization.shared.script.path,
       catch.aborts = TRUE,
       echo = TRUE,
       spaced = TRUE,
       verbose = TRUE,
       keep.source = TRUE)

log_close()

## DNN-Based MCC Model ---------------------------------------------------------
### DNN-Based Basic MCC Model --------------------------------------------------
stopifnot(file.exists(dnnb_mcc.script.path,
                      dnnb_mcc.eval.script.path,
                      ds.flatten.split.file))
#### Init Paths ----------------------------------------------------------------
dnnb_mcc.file <- file.path(data.dnn_mcc.basic.dir, 
                                       "dnnb_mcc.pre-trained.keras")

dnnb_mcc.train_history.file <- file.path(data.dnn_mcc.basic.dir, 
                                                     "dnnb_mcc.train_history.rds")

dnnb_mcc.eval.result.file <- file.path(data.dnn_mcc.basic.dir,
                                       "dnnb_mcc.eval.result.rds")

tblResults.dnnb.backup <- file.path(data.dnn_mcc.basic.dir,
                                       "tblResults.dnnb.backup.rds")

dnnb_mcc.plot_img.file <- file.path(dnnb_mcc.plots.dat.dir,
                                    "dnnb_mcc.model.png")


dnnb_mcc.eval.cm_img.file <- file.path(dnnb_mcc.plots.dat.dir,
                                            "dnnb_mcc.eval.cm.png")

dnnb_mcc.eval.plots_dat.file <- file.path(dnnb_mcc.plots.dat.dir,
                                          "dnnb_mcc.eval.plots_dat.rds")

if(!dir.exists(data.dnn_mcc.basic.dir))
  dir.create(data.dnn_mcc.basic.dir)

if(!dir.exists(dnnb_mcc.plots.dat.dir))
  dir.create(dnnb_mcc.plots.dat.dir)

#### Run Scripts ---------------------------------------------------------------
if(!file.exists(dnnb_mcc.eval.result.file)) {
  if(!file.exists(dnnb_mcc.file)) {
    source(dnnb_mcc.script.path, 
           catch.aborts = TRUE,
           echo = TRUE,
           spaced = TRUE,
           verbose = TRUE,
           keep.source = TRUE)
  }
  
  source(dnnb_mcc.eval.script.path,
         catch.aborts = TRUE,
         echo = TRUE,
         spaced = TRUE,
         verbose = TRUE,
         keep.source = TRUE)
}

#### Visualization of Evaluation Results ------------------------------------

open_logfile(".dnnb-mcc.visual.eval-results")
stopifnot(file.exists(dnnb_mcc.file,
                      dnnb_mcc.eval.result.file,
                      model_visualization.shared.script.path),
          exists("dnnb_mcc.plot_img.file"))

put_log("Loading pre-trained DNN-Based Basic MCC Model...")
dnnb_mcc <- keras3::load_model(dnnb_mcc.file)

put_log("The DNN-Based Basic MCC Model has been loaded from the backup file:
%1", dnnb_mcc.file)

dnnb_mcc |> plot_keras_model(to_file = dnnb_mcc.plot_img.file,
                             show_shapes = T)
# rm(dnnb_mcc)

if(file.exists(dnnb_mcc.train_history.file)){
  put_log("Loading the DNN-Based Basic MCC Model Train History...")
  
  dnnb_mcc.train_history <- readRDS(dnnb_mcc.train_history.file)
  
  put_log("The DNN-Based Basic MCC Model has been loaded from the backup file:
%1", dnnb_mcc.train_history.file)
  
  plot(dnnb_mcc.train_history) 
  
  best_metrics <- model.train_history.get_best_metrics(dnnb_mcc.train_history)
  put_log("The best values of the DNN-Based Basic MCC Model training result are as follows:
%1", capture.output(best_metrics))
#  accuracy         loss val_accuracy     val_loss 
# 0.9301116    0.2064773    0.9013734    0.2976910  

  # rm(dnnb_mcc.train_history)
} else {
  warning("The DNN-Based Basic MCC Model History backup file does not exist:
", dnnb_mcc.train_history.file)
}

put_log("Loading the DNNB MCC Model Evaluation Result object...")
dnnb_mcc.eval.result <- readRDS(dnnb_mcc.eval.result.file)

put_log("The DNNB MCC Model Evaluation Result object has been loaded 
from the following file:
%1", dnnb_mcc.eval.result.file)

put_log("The DNNB MCC Model Evaluation Result accuracy: %1", 
        dnnb_mcc.eval.result$accuracy)
# 0.8973456


put_log("Loading Results Table for `RF MCC` Model...")
tblResults.rf <- readRDS(tblResults.rf.backup)
put_log("The Results Table for `RF MCC` Model has been loading from the following file:
%1", tblResults.rf.backup)

tblResults.dnnb <- tblResults.rf |> tblResults.AddRow(method = "DNN Basic",
                                                      acc_value = dnnb_mcc.eval.result$accuracy,
                                                      loss = dnnb_mcc.eval.result$loss,
                                                      comment = "Dense Neural Network (DNN) Based Basic MCC model")
tblResults.kable(tblResults.dnnb)

put_log("Saving Results Table for `DNNB MCC` Model...")
saveRDS(tblResults.dnnb,
        file = tblResults.dnnb.backup)
put_log("The Results Table for `DNNB MCC` Model has been saved to the following file:
%1", tblResults.dnnb.backup)

#' Initialize the `plots.args` object containing argument values 
#' for the visualization helper functions being called in the following script 
#' about to launch:
plots.args <- init.plots_args(targets = dnnb_mcc.eval.result$targets,
                              predicted.probabilities = dnnb_mcc.eval.result$predicted.probs,
                              predicted.values = dnnb_mcc.eval.result$predicted.values,
                              plots_dat.file = dnnb_mcc.eval.plots_dat.file,
                              model_type = "Basic MCC",
                              alg_name = "DNN",
                              roc.plot_title = "ROC Curves for the DNNB MCC Model",
                              pca.plot_title = "Per-Class Accuracy (PCA) for the DNNB MCC Model",
                              pca.export_img.file_name = "dnnb-mcc.eval.pca.png",
                              pca.export_img.dir = dnnb_mcc.plots.dat.dir,
                              cm.plot_title = "Confusion Matrix for the DNNB MCC Model",
                              cm.export.img_file = dnnb_mcc.eval.cm_img.file,
                              cm.print.image = T)

put_log("The `plots.args` object of class `%1` has been created for use to generate 
a visual representation of the DNNB MCC model evaluation results.",
        class(plots.args))

rm(dnnb_mcc.eval.result)

#'Run the helper script specifically designed to visualize 
#'the MCC models evaluation results:
source(model_visualization.shared.script.path,
       catch.aborts = TRUE,
       echo = TRUE,
       spaced = TRUE,
       verbose = TRUE,
       keep.source = TRUE)

log_close()

### DNN-Based MCC Model Tuner --------------------------------------------------

stopifnot(file.exists(dnn_mcc.tuner.script.path,
                      tdnn_mcc.final.retrain.script.path,
                      tdnn_mcc.final.eval.script.path))

#### Init Paths ----------------------------------------------------------------
tdnn_mcc.best_hp.config.file <- file.path(dnn_mcc.tuner.dir,
                                               "tdnn-mcc.best-hp.config.rds")

tdnn_mcc.final.file <- file.path(dnn_mcc.tuner.dir, 
                                     "tdnn-mcc.final-model.keras")

tdnn_mcc.final.train_history.file <- file.path(dnn_mcc.tuner.dir, 
                                                      "tdnn-mcc.final-train-history.rds")

tdnn_mcc.final.eval_result.file <- file.path(dnn_mcc.tuner.dir,
                                        "tdnn-mcc.final.eval-result.rds")

tblResults.tdnn.backup <- file.path(dnn_mcc.tuner.dir,
                                        "tblResults.tdnn.backup.rds")

tdnn_mcc.final.plot_img.file <- file.path(dnn_mcc.tuner.plots.dat.dir, 
                                          "tdnn_mcc.final-model.png")


tdnn_mcc.final.eval.plots_dat.file <- file.path(dnn_mcc.tuner.plots.dat.dir,
                                          "tdnn-mcc.final.eval.plots_dat.rds")

tdnn_mcc.final.eval.conf.mx.img_file <- file.path(dnn_mcc.tuner.plots.dat.dir,
                                                  "tdnn-mcc.final.eval.confusion-matrix.png")

tdnn_mcc.final.eval.plots_dat.file <- file.path(dnn_mcc.tuner.plots.dat.dir,
                                                "tdnn-mcc.final.eval.plots_dat.rds")

if(!dir.exists(dnn_mcc.tuner.dir))
  dir.create(dnn_mcc.tuner.dir)

if(!dir.exists(dnn_mcc.tuner.plots.dat.dir))
  dir.create(dnn_mcc.tuner.plots.dat.dir)

#### Run Scripts ---------------------------------------------------------------

if(!file.exists(tdnn_mcc.final.eval_result.file)) {
  if(!file.exists(tdnn_mcc.final.file)) {
    if(!file.exists(tdnn_mcc.best_hp.config.file)) {
      source(dnn_mcc.tuner.script.path, 
             catch.aborts = TRUE,
             echo = TRUE,
             spaced = TRUE,
             verbose = TRUE,
             keep.source = TRUE)
    }

    source(tdnn_mcc.final.retrain.script.path,
           catch.aborts = TRUE,
           echo = TRUE,
           spaced = TRUE,
           verbose = TRUE,
           keep.source = TRUE)
  }

  source(tdnn_mcc.final.eval.script.path,
         catch.aborts = TRUE,
         echo = TRUE,
         spaced = TRUE,
         verbose = TRUE,
         keep.source = TRUE)
}

#### Visualization of Evaluation Results ---------------------------------------

open_logfile(".tdnn-mcc.visual.eval-results")
stopifnot(file.exists(tdnn_mcc.final.file,
                      tdnn_mcc.final.eval_result.file,
                      model_visualization.shared.script.path),
          exists("tdnn_mcc.final.plot_img.file"))

put_log("Loading pre-trained TDNN MCC Final Model...")
tdnn_mcc.final <- keras3::load_model(tdnn_mcc.final.file)

put_log("The TDNN MCC Final Model has been loaded from the backup file:
%1", tdnn_mcc.final.file)

tdnn_mcc.final |> plot_keras_model(to_file = tdnn_mcc.final.plot_img.file,
                             show_shapes = T)
# rm(tdnn_mcc.final)

if(file.exists(tdnn_mcc.final.train_history.file)){
  put_log("Loading the Tuned DNN MCC Final Model Train History...")
  tdnn_mcc.final.train_history <- readRDS(tdnn_mcc.final.train_history.file)
  
  put_log("The Tuned DNN MCC Final Model Train History has been loaded 
from the following file:
%1", tdnn_mcc.final.train_history.file)
  
  plot(tdnn_mcc.final.train_history)
  
  best_metrics <- model.train_history.get_best_metrics(tdnn_mcc.final.train_history)
  put_log("The best values of the Tuned DNN MCC Final Model training result are as follows:
%1", capture.output(best_metrics))
#  accuracy         loss val_accuracy     val_loss 
# 0.9337805    0.1783210    0.9070931    0.2982191   
  
  # rm(tdnn_mcc.final.train_history)
} else {
  warning("The Tuned DNN MCC Final Model History backup file does not exist:
%1", tdnn_mcc.final.train_history.file)
}

put_log("Loading the Tuned DNN-Based MCC Final Model Evaluation Result object...")
tdnn_mcc.final.eval.result <- readRDS(tdnn_mcc.final.eval_result.file)

put_log("The Tuned DNN-Based MCC Final Model Evaluation Result object 
has been loaded from the following file:
%1", tdnn_mcc.final.eval_result.file)

put_log("The Tuned DNN-Based MCC Final Model Evaluation Result accuracy: %1", 
        tdnn_mcc.final.eval.result$accuracy)
# 0.9035151

put_log("Loading Results Table for Tuned DNN MCC Model...")
tblResults.dnnb <- readRDS(tblResults.dnnb.backup)
put_log("The Results Table for Tuned DNN MCC Model has been loaded from the following file:
%1", tblResults.dnnb.backup)

tblResults.tdnn <- tblResults.dnnb |> tblResults.AddRow(method = "Tuned DNN",
                                              acc_value = tdnn_mcc.final.eval.result$accuracy,
                                              loss = tdnn_mcc.final.eval.result$loss,
                                              comment = "Fine-tuned DNN-Based MCC.")
tblResults.kable(tblResults.tdnn)

put_log("Saving Results Table for Tuned DNN MCC Model...")
saveRDS(tblResults.tdnn,
        file = tblResults.tdnn.backup)
put_log("The Results Table for Tuned DNN MCC Model has been saved to the following file:
%1", tblResults.tdnn.backup)


#' Initialize the `plots.args` object containing argument values 
#' for the visualization helper functions being called in the following script 
#' about to launch:
plots.args <- init.plots_args(targets = tdnn_mcc.final.eval.result$targets,
                              predicted.probabilities = tdnn_mcc.final.eval.result$predicted.probs,
                              predicted.values = tdnn_mcc.final.eval.result$predicted.values,
                              model_type = "Tuned MCC",
                              alg_name = "DNN",
                              roc.plot_title = "ROC Curves for the TDNN MCC Model",
                              pca.plot_title = "Per-Class Accuracy (PCA) for the TDNN MCC Model",
                              plots_dat.file = tdnn_mcc.final.eval.plots_dat.file,
                              pca.export_img.file_name = "tdnn.final.eval.pca.png",
                              pca.export_img.dir = dnn_mcc.tuner.plots.dat.dir,
                              cm.plot_title = "Confusion Matrix for the TDNN MCC Model",
                              cm.export.img_file = tdnn_mcc.final.eval.conf.mx.img_file,
                              cm.print.image = T)

#'Run the helper script specifically designed to visualize 
#'the MCC models evaluation results:
source(model_visualization.shared.script.path,
       catch.aborts = TRUE,
       echo = TRUE,
       spaced = TRUE,
       verbose = TRUE,
       keep.source = TRUE)

log_close()
## CNN-based MCC Model ---------------------------------------------------------
# Reference: https://tensorflow.rstudio.com/guides/keras/basics.html#callbacks

### CNN-based Basic MCC Model --------------------------------------------------
stopifnot(file.exists(cnnb_mcc.script.path,
                      cnnb_mcc.eval.script.path))

#### Init Paths ----------------------------------------------------------------

# cnn_mcc.x3d.test_set.bakup <- file.path(data.cnn_mcc.dir,
#                                         "x3d.test_set.rds")

cnnb_mcc.file <- file.path(data.cnnb_mcc.dir, 
                           "cnnb_mcc.pre-trained.keras")

cnnb_mcc.train_history.file <- file.path(data.cnnb_mcc.dir, 
                                         "cnnb_mcc.train_history.rds")

cnnb_mcc.eval.result.file <- file.path(data.cnnb_mcc.dir,
                                       "cnnb_mcc.eval.result.rds")

tblResults.cnnb.backup <- file.path(data.cnnb_mcc.dir,
                                       "tblResults.cnnb.backup.rds")
cnnb_mcc.plot_img.file <- file.path(cnnb_mcc.plots.dat.dir,
                                    "cnnb_mcc.model.png")

cnnb_mcc.eval.cm_img.file <- file.path(cnnb_mcc.plots.dat.dir,
                                       "cnnb_mcc.eval.cm.png")

cnnb_mcc.eval.plots_dat.file <- file.path(cnnb_mcc.plots.dat.dir,
                                          "cnnb_mcc.eval.plots_dat.rds")

if(!dir.exists(data.cnnb_mcc.dir))
  dir.create(data.cnnb_mcc.dir)

if(!dir.exists(cnnb_mcc.plots.dat.dir))
  dir.create(cnnb_mcc.plots.dat.dir)

#### Run Scripts ---------------------------------------------------------------

if(!file.exists(cnnb_mcc.eval.result.file)) {
  if(!file.exists(cnnb_mcc.file)) {
    source(cnnb_mcc.script.path, 
           catch.aborts = TRUE,
           echo = TRUE,
           spaced = TRUE,
           verbose = TRUE,
           keep.source = TRUE)
  }
  
  source(cnnb_mcc.eval.script.path,
         catch.aborts = TRUE,
         echo = TRUE,
         spaced = TRUE,
         verbose = TRUE,
         keep.source = TRUE)
}

#### Visualization of Evaluation Results ---------------------------------------

open_logfile(".cnnb-mcc.visual.eval-results")

stopifnot(file.exists(cnnb_mcc.file,
                      cnnb_mcc.eval.result.file,
                      model_visualization.shared.script.path))

put_log("Loading the pre-trained CNN-based Multiclass Classifier model...")
cnnb_mcc <- keras3::load_model(cnnb_mcc.file)
put_log("The pre-trained CNN-based Multiclass Classifier model 
has been loaded from the following backup file:
%1", cnnb_mcc.file)

cnnb_mcc |> plot_keras_model(to_file = cnnb_mcc.plot_img.file,
                             show_shapes = T)
# rm(cnnb_mcc)

if(file.exists(cnnb_mcc.train_history.file)){
  put_log("Loading the model training history...")
  cnn_mcc.train_history <- readRDS(cnnb_mcc.train_history.file)
  put_log("The model training history has been loaded from the backup file:
%1", cnnb_mcc.train_history.file)
  
  plot(cnn_mcc.train_history)
  
  best_metrics <- model.train_history.get_best_metrics(cnn_mcc.train_history)
  put_log("The best values of the CNNB MCC model training result are as follows:
%1", capture.output(best_metrics))
#  accuracy         loss val_accuracy     val_loss 
# 0.9070390    0.2745264    0.9250632    0.2219673 

  rm(cnn_mcc.train_history)
} else {
  warning("The CNNB MCC model history backup does not exist:
", cnnb_mcc.train_history.file)
}

put_log("Loading the CNNB MCC Model Evaluation Result object...")
cnnb_mcc.eval.result <- readRDS(cnnb_mcc.eval.result.file)

put_log("The CNNB MCC Model Evaluation Result object has been loaded 
from the following file:
%1", cnnb_mcc.eval.result.file)

put_log("The CNNB MCC Model Evaluation Result accuracy: %1", 
        cnnb_mcc.eval.result$accuracy)
# 0.92193329334259

put_log("Loading Results Table for `TDNN MCC` Model...")
tblResults.tdnn <- readRDS(tblResults.tdnn.backup)
put_log("The Results Table for `TDNN MCC` Model has been loading from the following file:
%1", tblResults.tdnn.backup)


tblResults.cnnb <- tblResults.tdnn |> tblResults.AddRow(method = "CNN Basic",
                                                        acc_value = cnnb_mcc.eval.result$accuracy,
                                                        loss = cnnb_mcc.eval.result$loss,
                                                        comment = "Convolutional Neural Network (CNN) Based Basic MCC.")
tblResults.kable(tblResults.cnnb)

put_log("Saving Results Table for `CNNB MCC` Model...")
saveRDS(tblResults.cnnb,
        file = tblResults.cnnb.backup)
put_log("The Results Table for `CNNB MCC` Model has been saved to the following file:
%1", tblResults.cnnb.backup)


#' Initialize the `plots.args` object containing argument values 
#' for the visualization helper functions being called in the following script 
#' about to launch:
plots.args <- init.plots_args(targets = cnnb_mcc.eval.result$targets,
                              predicted.probabilities = cnnb_mcc.eval.result$predicted.probs,
                              predicted.values = cnnb_mcc.eval.result$predicted.values,
                              plots_dat.file = cnnb_mcc.eval.plots_dat.file,
                              model_type = "Basic MCC",
                              alg_name = "CNN",
                              roc.plot_title = "ROC Curves for the CNNB MCC Model",
                              pca.plot_title = "Per-Class Accuracy (PCA) for the CNNB MCC Model",
                              pca.export_img.file_name = "cnnb-mcc.eval.pca.png",
                              pca.export_img.dir = cnnb_mcc.plots.dat.dir,
                              cm.plot_title = "Confusion Matrix for the CNNB MCC Model",
                              cm.export.img_file = cnnb_mcc.eval.cm_img.file,
                              cm.print.image = T)

put_log("The `plots.args` object of class `%1` has been created for use to generate 
a visual representation of the CNNB MCC model evaluation results.",
        class(plots.args))

# rm(cnnb_mcc.eval.result)

#'Run the helper script specifically designed to visualize 
#'the MCC models evaluation results:
source(model_visualization.shared.script.path,
       catch.aborts = TRUE,
       echo = TRUE,
       spaced = TRUE,
       verbose = TRUE,
       keep.source = TRUE)

log_close()

### CNN-based MCC Model Tuner --------------------------------------------------
stopifnot(file.exists(cnn_mcc.arch_tuner.script.path,
                      cnn_mcc.lr_tuner.script.path,
                      tcnn_mcc.final.retrain.script.path,
                      tcnn_mcc.final_test.script.path))

#### Init Paths ----------------------------------------------------------------
ds.0.1train.tcnn_mcc.tuner <- file.path(cnn_mcc.tuner.dir, 
                               "ds.0.1train.tcnn_mcc.tuner.rds")

tcnn_mcc.arch.best_hp.config.file <- file.path(cnn_mcc.tuner.dir, 
                                         paste0('arch-tuned.best-hp.config', 
                                                '.rds'))

tcnn_mcc.best_hp.config.file <- file.path(cnn_mcc.tuner.dir,
                                          "tcnn-mcc.best-hp.config.rds")

tcnn_mcc.final.file <- file.path(cnn_mcc.tuner.dir, 
                                 "tcnn-mcc.final-model.keras")

tcnn_mcc.final.train_history.file <- file.path(cnn_mcc.tuner.dir, 
                                               "tcnn-mcc.final-train-history.rds")

tcnn_mcc.final.eval_result.file <- file.path(cnn_mcc.tuner.dir,
                                             "tcnn-mcc.final.eval-result.rds")

tblResults.tcnn.backup <- file.path(cnn_mcc.tuner.dir,
                                    "tblResults.tcnn.backup.rds")

tblTotalResults.backup <- file.path(cnn_mcc.tuner.dir,
                                    "tblTotalResults.backup.rds")

tcnn_mcc.final.plot_img.file <- file.path(cnn_mcc.tuner.plots.dat.dir, 
                                          "tcnn_mcc.final-model.png")

tcnn_mcc.final.eval.plots_dat.file <- file.path(cnn_mcc.tuner.plots.dat.dir,
                                                "tcnn-mcc.final.eval.plots_dat.rds")

tcnn_mcc.final.eval.conf.mx.img_file <- file.path(cnn_mcc.tuner.plots.dat.dir,
                                                  "tcnn-mcc.final.eval.confusion-matrix.png")

tcnn_mcc.final.eval.plots_dat.file <- file.path(cnn_mcc.tuner.plots.dat.dir,
                                                "tcnn-mcc.final.eval.plots_dat.rds")

if(!dir.exists(cnn_mcc.tuner.dir))
  dir.create(cnn_mcc.tuner.dir)

if(!dir.exists(cnn_mcc.tuner.plots.dat.dir))
  dir.create(cnn_mcc.tuner.plots.dat.dir)

#### Run Scripts ---------------------------------------------------------------

if(!file.exists(tcnn_mcc.final.eval_result.file)) {
  if(!file.exists(tcnn_mcc.final.file)) {
    if(!file.exists(tcnn_mcc.best_hp.config.file)) {
      if(!file.exists(tcnn_mcc.arch.best_hp.config.file)) {
        source(cnn_mcc.arch_tuner.script.path, 
               catch.aborts = TRUE,
               echo = TRUE,
               spaced = TRUE,
               verbose = TRUE,
               keep.source = TRUE)
      }
      
      source(cnn_mcc.lr_tuner.script.path,
             catch.aborts = TRUE,
             echo = TRUE,
             spaced = TRUE,
             verbose = TRUE,
             keep.source = TRUE)
    }
    
    source(tcnn_mcc.final.retrain.script.path,
           catch.aborts = TRUE,
           echo = TRUE,
           spaced = TRUE,
           verbose = TRUE,
           keep.source = TRUE)
  }
  
  source(tcnn_mcc.final_test.script.path,
         catch.aborts = TRUE,
         echo = TRUE,
         spaced = TRUE,
         verbose = TRUE,
         keep.source = TRUE)
}

#### Final Test Results Visualization ------------------------------------------

open_logfile(".tcnn-mcc.visual.eval-results")

stopifnot(file.exists(tcnn_mcc.final.file,
                      tcnn_mcc.final.eval_result.file,
                      model_visualization.shared.script.path),
          exists("tcnn_mcc.final.plot_img.file"))

put_log("Loading pre-trained Tuned CNN-based MCC Final Model...")
tcnn_mcc.final <- keras3::load_model(tcnn_mcc.final.file)

put_log("The Tuned CNN-based MCC Final Model has been loaded from the backup file:
%1", tcnn_mcc.final.file)

tcnn_mcc.final |> plot_keras_model(to_file = tcnn_mcc.final.plot_img.file,
                                   show_shapes = T)
# rm(tcnn_mcc.final)

if(file.exists(tcnn_mcc.final.train_history.file)){
  put_log("Loading the Tuned CNN-based MCC Final Model Train History...")
  tcnn_mcc.final.train_history <- readRDS(tcnn_mcc.final.train_history.file)
  
  put_log("The Tuned CNN-based MCC Final Model Train History has been loaded 
from the following file:
%1", tcnn_mcc.final.train_history.file)
  
  plot(tcnn_mcc.final.train_history)
  # rm(tcnn_mcc.final.train_history)
  
  best_metrics <- model.train_history.get_best_metrics(tcnn_mcc.final.train_history)
  put_log("The best values of the Tuned CNN-based MCC Final Model training result are as follows:
%1", capture.output(best_metrics))
#  accuracy     f1_macro         loss val_accuracy val_f1_macro     val_loss 
# 0.9406126    0.9207393    0.1823343    0.9454636    0.9272678    0.1663086 
} else {
  warning("The Tuned CNN-based MCC Final Model History backup file does not exist:
%1", tcnn_mcc.final.train_history.file)
}

put_log("Loading the Tuned CNN-based MCC Final Model Evaluation Result object...")
tcnn_mcc.final.eval.result <- readRDS(tcnn_mcc.final.eval_result.file)

put_log("The Tuned CNN-based MCC Final Model Evaluation Result object 
has been loaded from the following file:
%1", tcnn_mcc.final.eval_result.file)

put_log("The Tuned CNN-based MCC Final Model Evaluation Result metrics: 
%1", capture.output(c('accuracy' = tcnn_mcc.final.eval.result$accuracy,
                         'f1_macro' = tcnn_mcc.final.eval.result$f1_macro,
                         'loss' = tcnn_mcc.final.eval.result$loss)))
#  accuracy  f1_macro      loss 
# 0.9487213 0.9190166 0.1859616

put_log("Loading Results Table for `CNNB MCC` Model...")
tblResults.cnnb <- readRDS(tblResults.cnnb.backup)
put_log("The Results Table for `CNNB MCC` Model has been loading from the following file:
%1", tblResults.cnnb.backup)

tblResults.cnnb_f1 <- tblResults.cnnb |> tblResults.AddColumn.F1Macro()

tblResults.tcnn <- tblResults.cnnb_f1 |> 
  tblResults_F1Macro.AddRow(method = "CNN Tuned (Final Test)",
                            acc_value = tcnn_mcc.final.eval.result$accuracy,
                            loss = tcnn_mcc.final.eval.result$loss,
                            f1_macro = tcnn_mcc.final.eval.result$f1_macro,
                            comment = "Fine-Tuned CNN-based MCC")

tblResults_F1Macro.kable(tblResults.tcnn)

put_log("Saving Results Table for `TCNN MCC` Model...")
saveRDS(tblResults.tcnn,
        file = tblResults.tcnn.backup)
put_log("The Results Table for `TCNN MCC` Model has been saved to the following file:
%1", tblResults.tcnn.backup)

# Total Results Table
if(!exists("tblResults.tcnn")) {
  put_log("Loading Results Table for `TCNN MCC` Model...")
  tblResults.tcnn <- readRDS(tblResults.tcnn.backup)
  put_log("The Results Table for `TCNN MCC` Model has been loading from the following file:
%1", tblResults.tcnn.backup)
}

# Total Results Table:
tblTotalResults <- tblResults.tcnn |> 
  tblResults.AddDiffColumn()

tblResults.Total_kable(tblTotalResults)


put_log("Saving Total Results Table...")
saveRDS(tblTotalResults,
        file = tblTotalResults.backup)
put_log("The Total Results Table has been saved to the following file:
%1", tblTotalResults.backup)

#' Initialize the `plots.args` object containing argument values 
#' for the visualization helper functions being called in the following script 
#' about to launch:
plots.args <- init.plots_args(targets = tcnn_mcc.final.eval.result$targets,
                              predicted.probabilities = tcnn_mcc.final.eval.result$predicted.probs,
                              predicted.values = tcnn_mcc.final.eval.result$predicted.values,
                              model_type = "Fine-Tuned MCC",
                              alg_name = "CNN",
                              roc.plot_title = "ROC Curves for the TCNN MCC Model",
                              pca.plot_title = "Per-Class Accuracy (PCA) for the TCNN MCC Model",
                              plots_dat.file = tcnn_mcc.final.eval.plots_dat.file,
                              pca.export_img.file_name = "tcnn.final.eval.pca.png",
                              pca.export_img.dir = cnn_mcc.tuner.plots.dat.dir,
                              cm.plot_title = "Confusion Matrix for the TCNN MCC Model",
                              cm.export.img_file = tcnn_mcc.final.eval.conf.mx.img_file,
                              cm.print.image = T)

#'Run the helper script specifically designed to visualize 
#'the MCC models evaluation results:
source(model_visualization.shared.script.path,
       catch.aborts = TRUE,
       echo = TRUE,
       spaced = TRUE,
       verbose = TRUE,
       keep.source = TRUE)

##### Reviewing the Most Frequent Error Results --------------------------------
x_test.files <- tcnn_mcc.final.eval.result$img_files

###### Target Value `1`--------------------------------------------------------

# Mistakenly predicted as `I` (47 cases of misclassification)
missclass.1_as_I <- recognition_err.table(tcnn_mcc.final.eval.result$predicted.values,
                                      tcnn_mcc.final.eval.result$targets,
                                      x_test.files,
                                      pred.char = 'I',
                                      target.char = '1')
str(missclass.1_as_I)
# dev.off()
print.missclass_image.grid(missclass.1_as_I,
                 tile = '6x100')
                 # geometry = "x160+5+5",
                 # image.annotate = F)

# Mistakenly predicted as `L` (52 cases of misclassification)
missclass.1_as_L <- recognition_err.table(tcnn_mcc.final.eval.result$predicted.values,
                                           tcnn_mcc.final.eval.result$targets,
                                           x_test.files,
                                           pred.char = 'L',
                                           target.char = '1')
str(missclass.1_as_L)
# dev.off()
print.missclass_image.grid(missclass.1_as_L,
                           tile = '6x100')

###### Target Value `I`-------------------------------------------------------------

# Mistakenly predicted as `1` (147 cases of misclassification)
missclass.I_as_1 <- recognition_err.table(tcnn_mcc.final.eval.result$predicted.values,
                                          tcnn_mcc.final.eval.result$targets,
                                          x_test.files,
                                          pred.char = '1',
                                          target.char = 'I')
str(missclass.I_as_1)
# dev.off()
print.missclass_image.grid(missclass.I_as_1,
                           tile = '6x100')
# geometry = "x160+5+5",
# image.annotate = F)

# Mistakenly predicted as `L` (33 cases of misclassification)
missclass.I_as_L <- recognition_err.table(tcnn_mcc.final.eval.result$predicted.values,
                                          tcnn_mcc.final.eval.result$targets,
                                          x_test.files,
                                          pred.char = 'L',
                                          target.char = 'I')
str(missclass.I_as_L)
# dev.off()
print.missclass_image.grid(missclass.I_as_L,
                           tile = '6x100')

###### Target Value `Q`-------------------------------------------------------------

# Mistakenly predicted as `9` (100 cases of misclassification)
missclass.Q_as_9 <- recognition_err.table(tcnn_mcc.final.eval.result$predicted.values,
                                          tcnn_mcc.final.eval.result$targets,
                                          x_test.files,
                                          pred.char = '9',
                                          target.char = 'Q')
str(missclass.Q_as_9)
# dev.off()
print.missclass_image.grid(missclass.Q_as_9,
                           tile = '6x100')

###### Target Value `G`-------------------------------------------------------------

# Mistakenly predicted as `9` (53 cases of misclassification)
missclass.G_as_9 <- recognition_err.table(tcnn_mcc.final.eval.result$predicted.values,
                                          tcnn_mcc.final.eval.result$targets,
                                          x_test.files,
                                          pred.char = '9',
                                          target.char = 'G')
str(missclass.G_as_9)
# dev.off()
print.missclass_image.grid(missclass.G_as_9,
                           tile = '6x100')

# Appendix: Device Used for Development & Testing -------------

# Ninkear Laptop:
# **************
# Ref: https://ninkear.com/collections/laptops

# Processor	13th Gen Intel(R) Core(TM) i7-13620H (2.40 GHz)
# Installed RAM	32.0 GB (31.7 GB usable)
# System type	64-bit operating system, x64-based processor

# Edition	Windows 11 Pro
# Version	25H2
# Installed on	12/14/2024
# OS build	26200.8973
# Experience	Windows Feature Experience Pack 1000.26100.344.0


