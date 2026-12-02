# Section 7: ResNet50 with transfer learning (Auggie)

inputs = keras.Input(shape=IMG_SHAPE)
x = data_augmentation(inputs)                          # only active during training
x = keras.layers.Resizing(128, 96)(x)                  # 80x60 -> 128x96
x = keras.layers.Rescaling(255.0)(x)                   # [0, 1] -> [0, 255]
x = keras.applications.resnet50.preprocess_input(x)    # ResNet's own preprocessing

# load ResNet50 without its top layer, built on top of our preprocessing
base_model = keras.applications.ResNet50(include_top=False, weights="imagenet", input_tensor=x)
for layer in base_model.layers:
    layer.trainable = False                            # freeze the pretrained layers

x = keras.layers.GlobalAveragePooling2D()(base_model.output)
x = keras.layers.Dropout(0.3)(x)
outputs = keras.layers.Dense(len(CLASSES_7), activation="softmax",
                             kernel_regularizer=keras.regularizers.l2(L2))(x)  # output layer
#Stage 1: 
resnet_model = keras.Model(inputs, outputs, name="resnet50_transfer")
print("Trainable parameters:", sum(np.prod(w.shape) for w in resnet_model.trainable_weights))

resnet_model.compile(loss="categorical_crossentropy",
                     optimizer=keras.optimizers.Adam(learning_rate=LR_SCRATCH),
                     metrics=["accuracy"])

history_resnet_head = resnet_model.fit(X_train, y_train,
                                       epochs=EPOCHS, verbose=1, batch_size=BATCH_SIZE,
                                       validation_data=(X_val, y_val),
                                       callbacks=make_callbacks())


evaluation_plots(history_resnet_head, "ResNet50, frozen base")


# Stage 2: 
for layer in base_model.layers:
    if layer.name.startswith("conv5") and not isinstance(layer, keras.layers.BatchNormalization):
        layer.trainable = True

resnet_model.compile(loss="categorical_crossentropy",
                     optimizer=keras.optimizers.Adam(learning_rate=LR_FINE_TUNE),
                     metrics=["accuracy"])
print("Trainable parameters:", sum(np.prod(w.shape) for w in resnet_model.trainable_weights))

history_resnet_ft = resnet_model.fit(X_train, y_train,
                                     epochs=EPOCHS, verbose=1, batch_size=BATCH_SIZE,
                                     validation_data=(X_val, y_val),
                                     callbacks=make_callbacks())

evaluation_plots(history_resnet_ft, "ResNet50, fine-tuned")


val_results.append(evaluate_model(resnet_model, X_val, y_val, CLASSES_7, "ResNet50"))
show_images(resnet_model, X_val, y_val, CLASSES_7)
pd.DataFrame(val_results)

resnet_model.save("models/resnet50_7class.keras")
