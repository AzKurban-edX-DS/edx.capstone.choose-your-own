#%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
# Basic CNN Multiclass Classifier (MCC) Model
#%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%

## Reference: Convolution Neural Network (CNN) 
# References:
# Building a Vision Inspection CNN for an Industrial Application
# https://towardsdatascience.com/building-a-vision-inspection-cnn-for-an-industrial-application-138936d7a34a/

# [*] Deep Learning Using R with keras (CNN) 
# https://databricks-prod-cloudfront.cloud.databricks.com/public/4027ec902e239c93eaaa8714f173bcfc/2961012104553482/4462572393058129/1806228006848429/latest.html

## Setup -----------------------------------------------------------------------

open_logfile(".cnnb-mcc.model-building")
stopifnot(file.exists(ds.split.train_0.8.backup.path),
          exists("cnnb_mcc.file"),
          exists("cnnb_mcc.train_history.file"))

start <- put_start_date()

## Load the Normalized Default Training Set ------------------------------------

put_log("Loading the Training Set of the standardized image data...")

ds.train <- load.train_set(ds.split.train_0.8.backup.path)

put_log("The Training Set of the standardized image data 
has been loaded from the following file:
%1", ds.split.train_0.8.backup.path)

x_train <- array_reshape(ds.train$x, 
                         c(nrow(ds.train$x), 
                           std_img.side, 
                           std_img.side, 
                           1L))

# class_groups = ds.train$class_groups
y_train <- ds.train$class_groups$classID

stopifnot(sum(as.character(y_train) != rownames(x_train)) == 0,
          length(y_train) == nrow(x_train))

# str(x_train)
# str(y_train)
# 
# dim(x_train)
# dim(y_train)

y_train.cat <- to_categorical(y_train)
colnames(y_train.cat) <- Y.Labels

put_log("The Class Labels vector has been converted to a categorical matrix with the following dimensions:
%1", capture.output(dim(y_train.cat)))
# [1] 132912     39

# str(y_train.cat)
head(y_train.cat)
{
  #      # $ & @ 0 1 2 3 4 5 6 7 8 9 A B C D E F G H I J K L M N P Q R S T U V W X Y Z
  # [1,] 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 1 0 0 0 0 0 0 0 0 0 0 0 0 0 0
  # [2,] 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 1 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
  # [3,] 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 1 0 0 0 0 0 0 0 0 0 0 0 0 0
  # [4,] 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 1 0 0 0 0 0 0 0
  # [5,] 0 0 0 0 0 0 0 0 0 0 1 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
  # [6,] 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 1 0 0 0 0 0 0 0 0 0 0 0
  invisible()
}


#### Size of the Training Set by Class -----------------------------------------
put_log("The Training Set is balanced by the set of Classes:
%1", capture.output(print(ds.train$class_groups$groupByClass, n = N.classes)))
{
  # A tibble: 39 × 2
  #    classID     n
  #    <fct>   <int>
#  1 #        3407
#  2 $        3407
#  3 &        3407
#  4 @        3407
#  5 0        3407
#  6 1        3407
#  7 2        3407
#  8 3        3407
#  9 4        3407
# 10 5        3407
# 11 6        3407
# 12 7        3407
# 13 8        3407
# 14 9        3407
# 15 A        3407
# 16 B        3407
# 17 C        3407
# 18 D        3407
# 19 E        3407
# 20 F        3407
# 21 G        3407
# 22 H        3407
# 23 I        3407
# 24 J        3407
# 25 K        3407
# 26 L        3407
# 27 M        3407
# 28 N        3407
# 29 P        3407
# 30 Q        3407
# 31 R        3407
# 32 S        3407
# 33 T        3407
# 34 U        3407
# 35 V        3407
# 36 W        3407
# 37 X        3407
# 38 Y        3407
# 39 Z        3407
  invisible(NULL)
}

rm(ds.train)

### Init CNNB MCC Model Paths ---------------------------------------------------

cnnb_mcc.checkpoints.dir <- file.path(data.cnnb_mcc.dir, "checkpoints")

cnnb_mcc.checkpoint.file.tmpl <- 
  file.path(cnnb_mcc.checkpoints.dir, 
            "{epoch:02d}-{val_loss:.2f}.keras")

if(!dir.exists(cnnb_mcc.checkpoints.dir))
  dir.create(cnnb_mcc.checkpoints.dir)

if(!dir.exists(cnnb_mcc.plots.dat.dir))
  dir.create(cnnb_mcc.plots.dat.dir)

## Building DNNB MCC Model -----------------------------------------------------
### Defining & Compiling the model ---------------------------------------------

cnnb_mcc.batch_size <- 128
cnnb_mcc.epochs <- 100
cnnb_mcc.vld_split <- 0.2

# Define a few parameters to be used in the CNN model

#> Now we define a CNN model with two 2D convolutional layers with max pooling, 
#> and the 2nd layer with additonal dropout to prevent overfitting. 
#> Then flatten the output and use two dense layers to connect to the categoires 
#> of the image. [*]

# [*] 3.3.1 Define a CNN model structure
cnnb_mcc.inputs <- layer_input(shape = shape(std_img.side, 
                                             std_img.side, 
                                             1L))
cnnb_mcc.outputs <- cnnb_mcc.inputs |>
  layer_conv_2d(filters = 32L,
                kernel_size = c(3L, 3L), 
                # strides = list(1L, 1L),
                activation = "relu") |>
  # layer_max_pooling_2d() |>
  layer_max_pooling_2d(pool_size = c(2, 2)) |>
  # layer_dropout(rate = 0.25) |>
  layer_conv_2d(filters = 64L, 
                kernel_size = c(3L, 3L),
                # strides = list(1L, 1L),
                activation = "relu") |>
  # layer_max_pooling_2d() |>
  layer_max_pooling_2d(pool_size = c(2L, 2L)) |>
  layer_dropout(rate = 0.25) |>
  layer_flatten() |>
  layer_dense(units = 128L, activation = "relu") |>
  layer_dropout(rate = 0.5) |>
  layer_dense(units = N.classes, activation = "softmax")


cnnb_mcc <- keras_model(cnnb_mcc.inputs, cnnb_mcc.outputs)

# Similar to DNN model, we need to compile the defined CNN model. [*]

# Compile model
cnnb_mcc |> compile(
  loss = loss_categorical_crossentropy,
  optimizer = keras3::optimizer_adamax(0.01),
  metrics = c('accuracy')
)

summary(cnnb_mcc)

### Training the model ---------------------------------------------------------

#> Now, we can train the model with our processed data. 
#> Each cnnb_mcc.epochs's history can be saved to track the progress. 
#> Please note, as we are not using GPU, it takes a few minutes to finish. 
#> Please be patient while waiting for the results. 
#> The training time can be significantly reduced if running on GPU. [*]
dim(x_train)
dim(y_train.cat)

cnnb_mcc.callbacks <- list(
  callback_early_stopping(patience = 3, monitor = 'val_accuracy'),
  callback_model_checkpoint(filepath = cnnb_mcc.checkpoint.file.tmpl,
                            monitor = "val_loss",
                            mode = max,
                            save_best_only = TRUE,
                            verbose = 1)#,
)

put_log("Training the CNN-based Multiclass Classifier (CNN MCC) Model...")
start <- put_start_date()

cl <- makeCluster(N_pcCores)
registerDoParallel(cl)

# Train model
cnnb_mcc.train_history <- cnnb_mcc |> 
  fit(x_train, 
      y_train.cat,
      epochs = cnnb_mcc.epochs,
      # batch_size = cnnb_mcc.batch_size,
      callbacks = cnnb_mcc.callbacks,
      validation_split = cnnb_mcc.vld_split
      #validation_data = tuple(x_test, y_test.cat)
  )
# acc: 0.8741

stopCluster(cl)
stopImplicitCluster()

plot(cnnb_mcc.train_history)


put_log("Saving the pre-trained CNN MCC Model...")
keras3::save_model(cnnb_mcc,
                   filepath = cnnb_mcc.file,
                   overwrite = TRUE)

put_log("The CNN MCC has been trained 
and saved in the following file:
  %1", cnnb_mcc.file)

put_log("Saving the CNN MCC Model History...")
saveRDS(cnnb_mcc.train_history,
        file = cnnb_mcc.train_history.file)

put_log("The CNN MCC Model History has been trained 
and saved in the following file:
  %1", cnnb_mcc.train_history.file)

put_log("The CNN MCC Model has been created and trained:
%1", capture.output(cnnb_mcc))

## Finalizing ------------------------------------------------------------------

put_end_date(start)

rm(x_train,
   y_train,
   y_train.cat,
   cnnb_mcc.callbacks)

log_close()


# =========================================================================
# Log End Time: 2026-09-19 13:37:28.090201
# Log Elapsed Time: 0 00:07:32
# =========================================================================
