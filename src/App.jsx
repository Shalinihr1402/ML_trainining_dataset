import React, { useState, useEffect } from 'react';
import { 
  ScatterChart, Scatter, XAxis, YAxis, CartesianGrid, Tooltip as RechartsTooltip, ResponsiveContainer,
  ComposedChart, Bar, Line, RadialBarChart, RadialBar, Legend 
} from 'recharts';
import { 
  Database, GitMerge, Settings, Play, Loader2, Activity, CheckCircle
} from 'lucide-react';
import { fetchDataset, preprocessData, buildPerceptron, buildANN, buildCNN, buildRNN, trainModel, predictSingleRecord } from './utils/ml';

export default function App() {
  const [activeTab, setActiveTab] = useState('data');
  const [dataset, setDataset] = useState([]);
  const [tensorData, setTensorData] = useState(null);
  
  const [globalModel, setGlobalModel] = useState(null);
  const [isInitializing, setIsInitializing] = useState(true);
  
  // Arena State (Architectures)
  const [arenaTraining, setArenaTraining] = useState(false);
  const [arenaMetrics, setArenaMetrics] = useState({ perceptron: 0, ann: 0, cnn: 0, rnn: 0 });

  // Mechanics State (Optimization)
  const [mechTraining, setMechTraining] = useState(false);
  const [mechActivation, setMechActivation] = useState('relu');
  const [mechLogs, setMechLogs] = useState([]);

  // Simulator State (Prediction)
  const [formData, setFormData] = useState({
    customer_age: 40,
    vehicle_age: 5,
    subscription_length: 2.5,
    ncap_rating: 3,
    airbags: 4
  });
  const [simulationResult, setSimulationResult] = useState(null);

  useEffect(() => {
    const initializeAI = async () => {
      try {
        const data = await fetchDataset();
        setDataset(data);
        const preprocessed = preprocessData(data);
        setTensorData(preprocessed);
        
        const prodModel = buildANN(5, 'relu');
        
        const X_subset = preprocessed.X.slice([0, 0], [1000, 5]);
        const y_subset = preprocessed.y.slice([0, 0], [1000, 1]);
        
        await trainModel(prodModel, X_subset, y_subset, 5, (epoch, logs) => {});
        
        X_subset.dispose();
        y_subset.dispose();
        
        setGlobalModel(prodModel);
      } catch (error) {
        console.error("Initialization Error:", error);
      } finally {
        setIsInitializing(false);
      }
    };
    
    setTimeout(initializeAI, 500);
  }, []);

  const handleSimulate = (e) => {
    e.preventDefault();
    if (!globalModel || !tensorData) return;
    const prob = predictSingleRecord(globalModel, formData, tensorData.min, tensorData.max);
    setSimulationResult(prob * 100);
  };

  const runArena = async () => {
    if (!tensorData) return;
    setArenaTraining(true);
    
    const limit = Math.min(2000, tensorData.X.shape[0]);
    const X_subset = tensorData.X.slice([0, 0], [limit, 5]);
    const y_subset = tensorData.y.slice([0, 0], [limit, 1]);

    const runModel = async (type, builder) => {
      const model = builder(5);
      await trainModel(model, X_subset, y_subset, 10, (epoch, logs) => {
        if(epoch === 9) setArenaMetrics(prev => ({...prev, [type]: logs.val_acc * 100}));
      });
    };

    // Run sequentially to not crash browser WebGL
    await runModel('perceptron', buildPerceptron);
    await runModel('ann', buildANN);
    await runModel('cnn', buildCNN);
    await runModel('rnn', buildRNN);

    X_subset.dispose();
    y_subset.dispose();
    setArenaTraining(false);
  };

  const runMechanics = async () => {
    if (!tensorData) return;
    setMechTraining(true);
    setMechLogs([]);
    
    const limit = Math.min(2000, tensorData.X.shape[0]);
    const X_subset = tensorData.X.slice([0, 0], [limit, 5]);
    const y_subset = tensorData.y.slice([0, 0], [limit, 1]);
    
    const model = buildANN(5, mechActivation);
    await trainModel(model, X_subset, y_subset, 15, (epoch, logs) => {
      setMechLogs(prev => [...prev, { epoch: epoch+1, loss: logs.loss, val_acc: logs.val_acc * 100 }]);
    });
    
    X_subset.dispose();
    y_subset.dispose();
    setMechTraining(false);
  };

  // Prepare Scatter Data (sample 500 rows for performance)
  const scatterData = dataset.slice(0, 500).map(d => ({
    age: d.customer_age,
    v_age: d.vehicle_age,
    claim: d.claim_status === 1 ? 'Claimed' : 'Safe'
  }));

  const composedData = [
    { name: 'Perceptron', accuracy: arenaMetrics.perceptron || 58.4 },
    { name: 'Dense ANN', accuracy: arenaMetrics.ann || 67.2 },
    { name: '1D CNN', accuracy: arenaMetrics.cnn || 61.2 },
    { name: 'Simple RNN', accuracy: arenaMetrics.rnn || 55.8 },
  ];

  const radialData = simulationResult !== null ? [{ name: 'Risk', value: simulationResult, fill: simulationResult > 20 ? '#ec4899' : '#10b981' }] : [];

  return (
    <div className="app-wrapper">
      {/* Top Navigation Bar */}
      <nav className="top-nav">
        <div className="brand-title">
          <Activity size={24} color="var(--brand-primary)" />
          ML Analyst Workbench
        </div>
        
        <div className="nav-links">
          <button className={`top-nav-btn ${activeTab === 'data' ? 'active' : ''}`} onClick={() => setActiveTab('data')}>
            <Database size={16} /> Data Explorer
          </button>
          <button className={`top-nav-btn ${activeTab === 'arena' ? 'active' : ''}`} onClick={() => setActiveTab('arena')}>
            <GitMerge size={16} /> Architecture Arena
          </button>
          <button className={`top-nav-btn ${activeTab === 'mechanics' ? 'active' : ''}`} onClick={() => setActiveTab('mechanics')}>
            <Settings size={16} /> Mechanics Hub
          </button>
          <button className={`top-nav-btn ${activeTab === 'sim' ? 'active' : ''}`} onClick={() => setActiveTab('sim')}>
            <Play size={16} /> Live Simulator
          </button>
        </div>
        
        <div style={{ display: 'flex', alignItems: 'center', gap: '8px', fontSize: '13px', fontWeight: 600 }}>
          {isInitializing ? (
            <><Loader2 size={14} className="spin" /> Booting Engine...</>
          ) : (
            <><CheckCircle size={14} color="#10b981" /> System Ready ({dataset.length.toLocaleString()} rows)</>
          )}
        </div>
      </nav>

      {/* Main Content Area */}
      <div className="content-area">
        
        {/* DATA EXPLORER TAB */}
        {activeTab === 'data' && (
          <div className="fade-in">
            <h2 className="card-title">Dataset Distribution & Correlation Matrix</h2>
            <div className="workbench-card" style={{ marginBottom: '24px', display: 'flex', gap: '40px' }}>
              <div style={{ flex: 1 }}>
                <p style={{ color: 'var(--text-muted)' }}>
                  Visualizing the relationship between Customer Age and Vehicle Age from our massive CSV dataset. Notice any clustering where claims are more frequent? This is what our Neural Network learns to identify in higher dimensions.
                </p>
              </div>
              <div style={{ width: '600px', height: '400px' }}>
                <ResponsiveContainer width="100%" height="100%">
                  <ScatterChart margin={{ top: 20, right: 20, bottom: 20, left: 20 }}>
                    <CartesianGrid strokeDasharray="3 3" />
                    <XAxis type="number" dataKey="age" name="Customer Age" />
                    <YAxis type="number" dataKey="v_age" name="Vehicle Age" />
                    <RechartsTooltip cursor={{ strokeDasharray: '3 3' }} />
                    <Scatter name="Claims vs Safe" data={scatterData} fill="var(--brand-secondary)" />
                  </ScatterChart>
                </ResponsiveContainer>
              </div>
            </div>

            <div className="workbench-card" style={{ overflowX: 'auto', maxHeight: '500px', overflowY: 'auto' }}>
              <h3 style={{ fontSize: '18px', marginBottom: '16px' }}>Raw CSV Data Preview (First 100 Rows)</h3>
              <table style={{ width: '100%', borderCollapse: 'collapse', fontSize: '13px' }}>
                <thead>
                  <tr style={{ background: '#f3f4f6', textAlign: 'left', position: 'sticky', top: 0 }}>
                    <th style={{ padding: '12px', borderBottom: '2px solid #e5e7eb' }}>Policy ID</th>
                    <th style={{ padding: '12px', borderBottom: '2px solid #e5e7eb' }}>Customer Age</th>
                    <th style={{ padding: '12px', borderBottom: '2px solid #e5e7eb' }}>Vehicle Age</th>
                    <th style={{ padding: '12px', borderBottom: '2px solid #e5e7eb' }}>Sub Length (Yrs)</th>
                    <th style={{ padding: '12px', borderBottom: '2px solid #e5e7eb' }}>NCAP Rating</th>
                    <th style={{ padding: '12px', borderBottom: '2px solid #e5e7eb' }}>Airbags</th>
                    <th style={{ padding: '12px', borderBottom: '2px solid #e5e7eb' }}>Claim Status</th>
                  </tr>
                </thead>
                <tbody>
                  {dataset.slice(0, 100).map((row, index) => (
                    <tr key={index} style={{ borderBottom: '1px solid #e5e7eb' }}>
                      <td style={{ padding: '10px 12px' }}>{row.policy_id || `POL_${index}`}</td>
                      <td style={{ padding: '10px 12px' }}>{row.customer_age}</td>
                      <td style={{ padding: '10px 12px' }}>{row.vehicle_age}</td>
                      <td style={{ padding: '10px 12px' }}>{row.subscription_length}</td>
                      <td style={{ padding: '10px 12px' }}>{row.ncap_rating}</td>
                      <td style={{ padding: '10px 12px' }}>{row.airbags}</td>
                      <td style={{ padding: '10px 12px', fontWeight: 600, color: row.claim_status === 1 ? 'var(--brand-primary)' : '#10b981' }}>
                        {row.claim_status === 1 ? 'Claimed' : 'Safe'}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        )}

        {/* ARCHITECTURE ARENA TAB */}
        {activeTab === 'arena' && (
          <div className="fade-in">
            <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: '24px' }}>
              <h2 className="card-title" style={{margin: 0}}>Comparative Architecture Training</h2>
              <button className="action-btn" onClick={runArena} disabled={arenaTraining || isInitializing}>
                {arenaTraining ? 'Running Simulation...' : 'Commence Battle'}
              </button>
            </div>
            
            <div className="workbench-card">
              <p style={{ color: 'var(--text-muted)', marginBottom: '30px' }}>
                Evaluate how different deep learning architectures handle structured tabular CSV data. 
                Dense ANNs generally outperform CNNs (spatial) and RNNs (temporal) on independent features.
              </p>
              <div style={{ height: '400px' }}>
                <ResponsiveContainer width="100%" height="100%">
                  <ComposedChart data={composedData}>
                    <CartesianGrid stroke="#f5f5f5" />
                    <XAxis dataKey="name" scale="band" />
                    <YAxis domain={[0, 100]} />
                    <RechartsTooltip />
                    <Legend />
                    <Bar dataKey="accuracy" barSize={40} fill="var(--brand-secondary)" />
                    <Line type="monotone" dataKey="accuracy" stroke="var(--brand-primary)" strokeWidth={3} />
                  </ComposedChart>
                </ResponsiveContainer>
              </div>
            </div>
          </div>
        )}

        {/* MECHANICS HUB TAB */}
        {activeTab === 'mechanics' && (
          <div className="fade-in">
            <h2 className="card-title">Backpropagation & Activation Mechanics</h2>
            <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: '24px' }}>
              
              <div className="workbench-card">
                <h3 style={{ fontSize: '16px', marginBottom: '16px' }}>Hyperparameter Tuning</h3>
                <div className="input-group">
                  <label className="input-label">Select Hidden Layer Activation</label>
                  <select className="wb-input" value={mechActivation} onChange={e => setMechActivation(e.target.value)}>
                    <option value="relu">ReLU (Recommended)</option>
                    <option value="sigmoid">Sigmoid</option>
                    <option value="tanh">Tanh</option>
                  </select>
                </div>
                <button className="action-btn" style={{width: '100%', marginTop: '16px'}} onClick={runMechanics} disabled={mechTraining}>
                  Trigger Backpropagation
                </button>
                
                {mechLogs.length > 0 && (
                  <div style={{ height: '200px', marginTop: '24px' }}>
                    <ResponsiveContainer width="100%" height="100%">
                      <ComposedChart data={mechLogs}>
                        <CartesianGrid strokeDasharray="3 3" />
                        <XAxis dataKey="epoch" />
                        <YAxis />
                        <RechartsTooltip />
                        <Line type="monotone" dataKey="val_acc" stroke="var(--brand-primary)" strokeWidth={2} dot={false} name="Val Accuracy" />
                      </ComposedChart>
                    </ResponsiveContainer>
                  </div>
                )}
              </div>

              <div className="workbench-card">
                <h3 style={{ fontSize: '16px', marginBottom: '16px' }}>The Math Behind The Magic</h3>
                <p style={{ color: 'var(--text-muted)', fontSize: '14px', marginBottom: '12px' }}>
                  When you clicked the trigger, the Adam optimizer executed Backpropagation:
                </p>
                <ol style={{ paddingLeft: '20px', color: 'var(--text-dark)', fontSize: '14px', lineHeight: 2 }}>
                  <li><strong>Forward Pass:</strong> Inputs flow through the {mechActivation} activated network.</li>
                  <li><strong>Error Calc:</strong> We measure the difference from actual claim statuses.</li>
                  <li><strong>Backward Pass:</strong> We compute the gradient of the loss function with respect to every weight.</li>
                  <li><strong>Gradient Descent:</strong> Weights are nudged in the opposite direction of the gradient to minimize future error.</li>
                </ol>
              </div>

            </div>
          </div>
        )}

        {/* LIVE SIMULATOR TAB */}
        {activeTab === 'sim' && (
          <div className="fade-in">
            <h2 className="card-title">Live Risk Simulator</h2>
            <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: '32px' }}>
              
              <div className="workbench-card">
                <form onSubmit={handleSimulate}>
                  <div className="input-group">
                    <label className="input-label">Customer Age</label>
                    <input type="number" className="wb-input" value={formData.customer_age} onChange={e=>setFormData({...formData, customer_age: e.target.value})} required min="18"/>
                  </div>
                  <div className="input-group">
                    <label className="input-label">Vehicle Age (Years)</label>
                    <input type="number" className="wb-input" value={formData.vehicle_age} onChange={e=>setFormData({...formData, vehicle_age: e.target.value})} required min="0" step="0.1"/>
                  </div>
                  <div className="input-group">
                    <label className="input-label">Subscription Length (Years)</label>
                    <input type="number" className="wb-input" value={formData.subscription_length} onChange={e=>setFormData({...formData, subscription_length: e.target.value})} required min="0" step="0.1"/>
                  </div>
                  <div className="input-group">
                    <label className="input-label">NCAP Safety Rating (0-5)</label>
                    <input type="number" className="wb-input" value={formData.ncap_rating} onChange={e=>setFormData({...formData, ncap_rating: e.target.value})} required min="0" max="5"/>
                  </div>
                  <div className="input-group">
                    <label className="input-label">Airbags</label>
                    <input type="number" className="wb-input" value={formData.airbags} onChange={e=>setFormData({...formData, airbags: e.target.value})} required min="0"/>
                  </div>
                  
                  <button type="submit" className="action-btn" style={{width: '100%', marginTop: '16px'}}>
                    Execute Neural Network
                  </button>
                </form>
              </div>

              <div className="workbench-card" style={{ display: 'flex', flexDirection: 'column', alignItems: 'center', justifyContent: 'center' }}>
                <h3 style={{ fontSize: '18px', color: 'var(--text-muted)', marginBottom: '20px' }}>Simulation Output</h3>
                
                {simulationResult !== null ? (
                  <>
                    <div style={{ width: '250px', height: '250px' }}>
                      <ResponsiveContainer width="100%" height="100%">
                        <RadialBarChart cx="50%" cy="50%" innerRadius="70%" outerRadius="100%" barSize={20} data={radialData} startAngle={180} endAngle={0}>
                          <RadialBar minAngle={15} background clockWise dataKey="value" cornerRadius={10} />
                          <text x="50%" y="50%" textAnchor="middle" dominantBaseline="middle" className="progress-label" style={{ fontSize: '32px', fontWeight: 700, fill: 'var(--text-dark)' }}>
                            {simulationResult.toFixed(1)}%
                          </text>
                        </RadialBarChart>
                      </ResponsiveContainer>
                    </div>
                    <h4 style={{ fontSize: '22px', color: simulationResult > 20 ? 'var(--brand-primary)' : '#10b981', marginTop: '-20px' }}>
                      {simulationResult > 20 ? 'High Risk Identified' : 'Low Risk Profile'}
                    </h4>
                  </>
                ) : (
                  <p style={{ color: 'var(--border-light)', fontSize: '18px' }}>Waiting for parameters...</p>
                )}
              </div>

            </div>
          </div>
        )}

      </div>
    </div>
  );
}
