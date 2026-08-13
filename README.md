# ML Analyst Workbench: Insurance Claim Prediction

This project is an Enterprise-grade Machine Learning Analyst Workbench built to predict insurance claims using Deep Learning architectures (Perceptron, ANN, CNN, RNN).

## 🚀 Getting Started

### Prerequisites
Make sure you have [Node.js](https://nodejs.org/) installed on your machine.

### Installation & Running
1. Open your terminal in this folder (`D:\shashank`).
2. Run `npm install` to install all necessary dependencies (React, TensorFlow.js, Recharts, PapaParse).
3. Run `npm run dev` to start the development server.
4. Open the local URL provided in your terminal (usually `http://localhost:5173/`).

## 📊 The Dataset
This project uses a **Real-World CSV Dataset** containing over 58,000 historical insurance claim records.
- **Where is it?** The dataset is located in the `public/data.csv` file. 
- **How is it used?** When the application starts, it dynamically fetches and parses this CSV using `PapaParse` and trains the Artificial Neural Network in real-time right inside the browser using `TensorFlow.js`.

## 🎓 Academic Requirements Addressed
This project fulfills the assignment requirements through the following Workbench tabs:
- **Data Explorer**: Visualizes the CSV data using scatter plots and raw data tables.
- **Architecture Arena**: Simultaneously trains and compares 4 different Deep Learning models (Perceptron, Feedforward ANN, 1D CNN, and Simple RNN).
- **Mechanics Hub**: Explains the Backpropagation optimization engine and allows for Activation Function tuning (ReLU, Sigmoid, Tanh).
- **Live Simulator**: A risk calculator to run inferences using the trained Artificial Neural Network.

## Tech Stack
- **Frontend**: React (Vite)
- **Styling**: Vanilla CSS (Custom Light-Mode Workbench Aesthetics)
- **Machine Learning**: TensorFlow.js (`@tensorflow/tfjs`)
- **Data Parsing**: PapaParse
- **Data Visualization**: Recharts
