import * as tf from '@tensorflow/tfjs';
import Papa from 'papaparse';

// 1. Fetch and Parse External CSV Data
export const fetchDataset = () => {
  return new Promise((resolve, reject) => {
    Papa.parse('/data.csv', {
      download: true,
      header: true,
      dynamicTyping: true,
      skipEmptyLines: true,
      complete: (results) => {
        // We have 58k rows, let's limit to 10k for web performance if needed, 
        // or just return all and let TFJS handle it. (Returning all 58k).
        const data = results.data.filter(d => d.claim_status !== undefined && d.customer_age !== undefined);
        resolve(data);
      },
      error: (error) => {
        reject(error);
      }
    });
  });
};

// 2. Preprocess Data (Scale and convert to Tensors)
export const preprocessData = (data) => {
  // Extract 5 specific features to match our InputShape of 5
  // Features: customer_age, vehicle_age, subscription_length, ncap_rating, airbags
  const features = data.map(d => [
    d.customer_age || 0, 
    d.vehicle_age || 0, 
    d.subscription_length || 0, 
    d.ncap_rating || 0, 
    d.airbags || 0
  ]);
  const labels = data.map(d => d.claim_status || 0);

  // Convert to Tensors
  const tfFeatures = tf.tensor2d(features);
  const tfLabels = tf.tensor2d(labels, [labels.length, 1]);

  // Normalize (Min-Max Scaling for simplicity)
  const min = tfFeatures.min(0);
  const max = tfFeatures.max(0);
  const normalizedFeatures = tfFeatures.sub(min).div(max.sub(min));

  return { X: normalizedFeatures, y: tfLabels, min, max };
};

// New: Predict a single real-world record
export const predictSingleRecord = (model, record, min, max) => {
  if (!model || !min || !max) return null;
  
  // Create tensor for single record matching the 5 features
  const features = [[
    Number(record.customer_age), 
    Number(record.vehicle_age), 
    Number(record.subscription_length), 
    Number(record.ncap_rating), 
    Number(record.airbags)
  ]];
  
  const tfFeatures = tf.tensor2d(features);
  
  // Normalize using the saved min/max from training data
  const normalizedFeatures = tfFeatures.sub(min).div(max.sub(min));
  
  // Predict
  const prediction = model.predict(normalizedFeatures);
  const probability = prediction.dataSync()[0];
  
  // Cleanup tensors
  tfFeatures.dispose();
  normalizedFeatures.dispose();
  prediction.dispose();
  
  return probability;
};

// 3. Model Builders
export const buildPerceptron = (inputShape, activation = 'sigmoid') => {
  const model = tf.sequential();
  model.add(tf.layers.dense({ units: 1, inputShape: [inputShape], activation }));
  return model;
};

export const buildANN = (inputShape, activation = 'relu') => {
  const model = tf.sequential();
  model.add(tf.layers.dense({ units: 16, inputShape: [inputShape], activation }));
  model.add(tf.layers.dropout({ rate: 0.2 }));
  model.add(tf.layers.dense({ units: 8, activation }));
  model.add(tf.layers.dense({ units: 1, activation: 'sigmoid' }));
  return model;
};

export const buildCNN = (inputShape) => {
  const model = tf.sequential();
  model.add(tf.layers.reshape({ targetShape: [inputShape, 1], inputShape: [inputShape] }));
  model.add(tf.layers.conv1d({ filters: 16, kernelSize: 2, activation: 'relu' }));
  model.add(tf.layers.maxPooling1d({ poolSize: 2 }));
  model.add(tf.layers.flatten());
  model.add(tf.layers.dense({ units: 8, activation: 'relu' }));
  model.add(tf.layers.dense({ units: 1, activation: 'sigmoid' }));
  return model;
};

// Simple RNN
export const buildRNN = (inputShape) => {
  const model = tf.sequential();
  model.add(tf.layers.reshape({ targetShape: [inputShape, 1], inputShape: [inputShape] }));
  model.add(tf.layers.simpleRNN({ units: 8, activation: 'relu' }));
  model.add(tf.layers.dense({ units: 1, activation: 'sigmoid' }));
  return model;
};

// 4. Training Function with Callback
export const trainModel = async (model, X, y, epochs, onEpochEnd) => {
  model.compile({
    optimizer: 'adam',
    loss: 'binaryCrossentropy',
    metrics: ['accuracy']
  });

  return await model.fit(X, y, {
    epochs: epochs,
    batchSize: 64, // Increased batch size for the massive 58k CSV dataset
    validationSplit: 0.2,
    callbacks: {
      onEpochEnd: (epoch, logs) => {
        onEpochEnd(epoch, logs);
      }
    }
  });
};
