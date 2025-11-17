import tensorflow as tf
from tensorflow.keras import layers
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split

# so we can import utils notebook (delete if working on Pycharm), you might need to change it to your working directory path
import import_ipynb
import utils





###############################################################################
#                                                                             #
#              Parameters you can change, but don't have to                   #
#                                                                             #
###############################################################################


# number of ResNet blocks for the first ResNet and the kernel size.
RESNET_1_BLOCKS = 3 
RESNET_1_KERNEL_SIZE = 15
RESNET_1_KERNEL_NUM = 64


###############################################################################
#                                                                             #
#                        Parameters you need to choose                        #
#                                                                             #
###############################################################################


# number of ResNet blocks for the second ResNet, dilation list to repeat and the kernel size.

RESNET_2_BLOCKS = 1 
RESNET_2_KERNEL_SIZE = 5  # good start may be 3/5
RESNET_2_KERNEL_NUM = 64
DILATION =  [1, 2, 4, 8]


# percentage of dropout for the dropout layer
DROPOUT = 0.1 # good start may be 0.1-0.5

# number of epochs, Learning rate and Batch size
EPOCHS = 100
LR = 0.0005 # good start may be 0.0001/0.001/0.01
BATCH = 128 # good start may be 32/64/128




def resnet_1(input_layer):
    """
    ResNet layer - input -> BatchNormalization -> Conv1D -> Relu -> BatchNormalization -> Conv1D -> Relu -> Add
    :param input_layer: input layer for the ResNet
    :return: last layer of the ResNet
    """
    for i in range(RESNET_1_BLOCKS):
        batch_norm_layer = layers.BatchNormalization()(input_layer)
        conv1d_layer = layers.Conv1D(RESNET_1_KERNEL_NUM, RESNET_1_KERNEL_SIZE, activation='relu', padding='same')(batch_norm_layer)
        batch_norm_layer = layers.BatchNormalization()(conv1d_layer)
        input_layer = layers.Conv1D(RESNET_1_KERNEL_NUM, RESNET_1_KERNEL_SIZE, activation='relu', padding='same')(batch_norm_layer) + input_layer
    return input_layer




def resnet_2(input_layer):  # TODO: implement this!
    """
    Dilated ResNet layer - input -> BatchNormalization -> dilated Conv1D -> Relu -> BatchNormalization -> dilated Conv1D -> Relu -> Add
    :param input_layer: input layer for the ResNet
    :return: last layer of the ResNet
    """
    repeated_dilations = []
    for _ in range(RESNET_2_BLOCKS):
        repeated_dilations.extend(DILATION)

    output = input_layer
    for rate in repeated_dilations:
        residual = output
        x = layers.BatchNormalization()(output)
        x = layers.Conv1D(filters=RESNET_2_KERNEL_NUM,
                          kernel_size=RESNET_2_KERNEL_SIZE,
                          dilation_rate=rate,
                          padding="same",
                          activation="relu")(x)
        x = layers.BatchNormalization()(x)
        x = layers.Conv1D(filters=RESNET_2_KERNEL_NUM,
                          kernel_size=RESNET_2_KERNEL_SIZE,
                          dilation_rate=rate,
                          padding="same",
                          activation="relu")(x)
        output = layers.Add()([residual, x])

    return output




def build_network():
    """
    builds the neural network architecture as shown in the exercise.
    :return: a Keras Model
    """
    # input, shape (NB_MAX_LENGTH,FEATURE_NUM)
    input_layer = tf.keras.Input(shape=(utils.NB_MAX_LENGTH, utils.FEATURE_NUM))

    # Conv1D -> shape = (NB_MAX_LENGTH, RESNET_1_KERNEL_NUM)
    conv1d_layer = layers.Conv1D(RESNET_1_KERNEL_NUM, RESNET_1_KERNEL_SIZE, padding='same')(input_layer)

    # first ResNet -> shape = (NB_MAX_LENGTH, RESNET_1_KERNEL_NUM)
    resnet_layer = resnet_1(conv1d_layer)

    # Conv1D -> shape = (NB_MAX_LENGTH, RESNET_2_KERNEL_NUM)
    conv1d_layer = layers.Conv1D(RESNET_2_KERNEL_NUM, RESNET_2_KERNEL_SIZE, padding="same")(resnet_layer)

    # second ResNet -> shape = (NB_MAX_LENGTH, RESNET_2_KERNEL_NUM)
    resnet_layer = resnet_2(conv1d_layer)

    x = layers.Dropout(DROPOUT)(resnet_layer)
    x = layers.Conv1D(max(1, RESNET_2_KERNEL_NUM // 2), RESNET_2_KERNEL_SIZE, activation="elu", padding="same")(x)
    output_layer = layers.Dense(utils.OUTPUT_SIZE)(x)

    model = tf.keras.Model(inputs=input_layer, outputs=output_layer)
    return model






def plot_val_train_loss(history):
    """
    plots the train and validation loss of the model at each epoch, saves it in 'model_loss_history.png'
    :param history: history object (output of fit function)
    :return: None
    """
    ig, axes = plt.subplots(1, 1, figsize=(15,3))
    axes.plot(history.history['loss'], label='Training loss')
    axes.plot(history.history['val_loss'], label='Validation loss')
    axes.legend()
    axes.set_title("Train and Val MSE loss")

    plt.savefig("C:/Users/yairt/Desktop/university/3D Data Processing in Structural Biology/EX3/Ex4Files/model_loss_history")  # TODO: you can change the path here




if __name__ == '__main__':

    model = build_network()

    # you can load here your input and output data
    X = np.load("C:/Users/yairt/Desktop/university/3D Data Processing in Structural Biology/EX3/train_input.npy")
    Y = np.load("C:/Users/yairt/Desktop/university/3D Data Processing in Structural Biology/EX3/train_labels.npy")

    # X = numpy array of shape (1974,NB_MAX_LENGTH,FEATURE_NUM) of all the data input.
    # Y = numpy array of shape (1974,NB_MAX_LENGTH,OUTPUT_SIZE) of all the data labels.

    # split into validation and test sets as you like
    X_train, X_val, Y_train, Y_val = train_test_split(X, Y, test_size=0.1, random_state=42)

    # b)
    #  compile model using Adam optimizer (with learning rate of your choice) and MSE loss.
    adam = tf.keras.optimizers.Adam(learning_rate=LR)
    model.compile(optimizer=adam, loss='mse')

    # c)
    # fit model (use EPOCH for epoch parameter and BATCH for batch_size parameter)
    history = model.fit(X_train, Y_train, epochs=EPOCHS, batch_size=BATCH, validation_data=(X_val, Y_val))
    model.summary()


    # d)
    # save model
    model.save("C:/Users/yairt/Desktop/university/3D Data Processing in Structural Biology/EX3/trained_model.keras")
    plot_val_train_loss(history)
    # Part 3
    from utils import generate_input, matrix_to_pdb, get_seq_aa,NB_CHAIN_ID

    pdb_path = "C:/Users/yairt/Desktop/university/3D Data Processing in Structural Biology/EX3/6xw6/6xw6.pdb"
    x_sample = np.expand_dims(generate_input(pdb_path), axis=0)
    y_output = model.predict(x_sample)[0]

    sequence, _ = get_seq_aa(pdb_path, NB_CHAIN_ID)
    matrix_to_pdb(sequence, y_output, "C:/Users/yairt/Desktop/university/3D Data Processing in Structural Biology/EX3/Ex4Files/6xw6_output.pdb")


