import tensorflow as tf
from tensorflow.keras import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout

train_data,val_data = tf.keras.utils.image_dataset_from_directory('Training',image_size = (128,128),batch_size=32,validation_split=0.2,subset='both',seed=123)

test_data = tf.keras.utils.image_dataset_from_directory('Testing',image_size = (128,128),batch_size=32,shuffle=False)

model = Sequential([tf.keras.layers.Rescaling(1./255),
                    
    Conv2D(32,(3,3),activation='relu'),
    
    MaxPooling2D(2,2),

    Conv2D(64,(3,3),activation='relu'),
    
    MaxPooling2D(2,2),

    Conv2D(128,(3,3),activation='relu'),
    
    MaxPooling2D(2,2),

    Flatten(),

    Dense(128,activation='relu'),

    Dropout(0.5),

    Dense(4,activation='softmax')

])

model.summary()

model.compile(optimizer='adam',loss='sparse_categorical_crossentropy',metrics=['accuracy'])

model.fit(train_data,validation_data=val_data,epochs = 10)

model.save('brain_tumor_cnn.keras')

print('\n\n ----- Model Saved Successfully!! -----')