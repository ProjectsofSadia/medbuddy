import React, { useState, useEffect } from 'react';
import { Activity, Heart, Pill, UserCheck, Phone, Plus, Download, Calendar, AlertCircle, Bell, Droplets, Zap, Moon, Smile, TrendingUp, Users, BookOpen, MapPin, Clock } from 'lucide-react';

const MedBuddy = () => {
  const [currentUser, setCurrentUser] = useState(null);
  const [activeTab, setActiveTab] = useState('home');
  const [isSignup, setIsSignup] = useState(false);
  const [currentTime, setCurrentTime] = useState(new Date());
  const [showVitalsModal, setShowVitalsModal] = useState(false);
  const [showCrisisModal, setShowCrisisModal] = useState(false);

  const [users, setUsers] = useState([
    { 
      id: 'MCD123456789', 
      password: 'demo123', 
      firstName: 'Sarah', 
      lastName: 'Johnson',
      dob: '1985-03-15',
      phone: '(555) 123-4567',
      plan: 'Medicaid Standard',
      type: 'medicaid'
    },
    { 
      id: 'MCR987654321', 
      password: 'demo123', 
      firstName: 'Robert', 
      lastName: 'Smith',
      dob: '1942-11-22',
      phone: '(555) 987-6543',
      plan: 'Medicare Advantage Plus',
      type: 'medicare'
    }
  ]);

  const [medications, setMedications] = useState([
    { id: 1, name: 'Metformin', dosage: '500mg', time: '08:00', taken: false, remaining: 28, total: 30, color: 'bg-blue-100' },
    { id: 2, name: 'Lisinopril', dosage: '10mg', time: '08:00', taken: true, remaining: 22, total: 30, color: 'bg-red-100' },
    { id: 3, name: 'Atorvastatin', dosage: '20mg', time: '20:00', taken: false, remaining: 45, total: 60, color: 'bg-yellow-100' },
    { id: 4, name: 'Vitamin D3', dosage: '1000 IU', time: '08:00', taken: true, remaining: 58, total: 60, color: 'bg-purple-100' }
  ]);

  const [vitals, setVitals] = useState({
    bloodSugar: 142,
    bloodPressure: '128/82',
    heartRate: 72,
    weight: 165,
    temperature: 98.6
  });

  const [wellness, setWellness] = useState({
    mood: 7,
    energy: 6,
    sleep: 8,
    hydration: 5,
    pain: 2
  });

  const [healthScore, setHealthScore] = useState(82);

  useEffect(() => {
    const timer = setInterval(() => setCurrentTime(new Date()), 1000);
    return () => clearInterval(timer);
  }, []);

  const calculateHealthScore = () => {
    const vitalScore = Math.min(100, ((vitals.heartRate >= 60 && vitals.heartRate <= 100 ? 25 : 15) +
                                     (vitals.bloodSugar >= 70 && vitals.bloodSugar <= 180 ? 25 : 15) +
                                     (wellness.mood * 3) + (wellness.energy * 3) + (wellness.sleep * 2)));
    setHealthScore(Math.round(vitalScore));
  };

  useEffect(() => {
    calculateHealthScore();
  }, [vitals, wellness]);

  const handleLogin = (e) => {
    e.preventDefault();
    const formData = new FormData(e.target);
    const memberId = formData.get('memberId');
    const password = formData.get('password');
    
    const user = users.find(u => u.id === memberId && u.password === password);
    if (user) {
      setCurrentUser(user);
    } else {
      alert('Invalid credentials. Try MCD123456789 or MCR987654321 with password: demo123');
    }
  };

  const handleSignup = (e) => {
    e.preventDefault();
    const formData = new FormData(e.target);
    const newUser = {
      id: formData.get('memberId'),
      password: formData.get('password'),
      firstName: formData.get('firstName'),
      lastName: formData.get('lastName'),
      dob: formData.get('dob'),
      phone: formData.get('phone'),
      plan: formData.get('memberId').startsWith('MCD') ? 'Medicaid Standard' : 'Medicare Advantage',
      type: formData.get('memberId').startsWith('MCD') ? 'medicaid' : 'medicare'
    };

    if (users.find(u => u.id === newUser.id)) {
      alert('Account already exists with this ID');
      return;
    }

    setUsers([...users, newUser]);
    setCurrentUser(newUser);
  };

  const takeMedication = (medId) => {
    setMedications(meds => 
      meds.map(med => 
        med.id === medId 
          ? { ...med, taken: true, remaining: med.remaining - 1 }
          : med
      )
    );
  };

  const updateVitals = (newVitals) => {
    setVitals({ ...vitals, ...newVitals });
    setShowVitalsModal(false);
  };

  const updateWellness = (metric, value) => {
    setWellness({ ...wellness, [metric]: value });
  };

  const getAISuggestion = () => {
    if (wellness.hydration < 5) return "Consider drinking water. Staying hydrated helps medication absorption.";
    if (wellness.mood < 4) return "Take a 5-minute break. Mental health affects physical recovery.";
    if (wellness.energy < 4) return "Light movement might help. Even 2 minutes of stretching can boost energy.";
    if (vitals.bloodSugar > 180) return "Monitor blood sugar closely. Consider consulting your doctor if levels remain high.";
    return "You're doing great! Keep up with your medication schedule.";
  };

  const getRiskLevel = () => {
    const riskFactors = [
      wellness.mood < 3,
      wellness.energy < 3,
      wellness.pain > 8,
      vitals.bloodSugar > 200
    ].filter(Boolean).length;

    if (riskFactors >= 2) return 'high';
    if (riskFactors === 1) return 'medium';
    return 'low';
  };

  if (!currentUser) {
    return (
      <div className="min-h-screen bg-gradient-to-br from-green-50 to-emerald-100 flex items-center justify-center p-4">
        <div className="bg-white rounded-2xl shadow-xl w-full max-w-md p-8">
          <div className="text-center mb-8">
            <div className="bg-green-100 w-16 h-16 rounded-full flex items-center justify-center mx-auto mb-4">
              <Heart className="w-8 h-8 text-green-600" />
            </div>
            <h1 className="text-2xl font-bold text-gray-900 mb-2">MedBuddy</h1>
            <p className="text-gray-600">AI-Powered Healthcare Companion</p>
          </div>

          {!isSignup ? (
            <form onSubmit={handleLogin} className="space-y-6">
              <div>
                <label htmlFor="memberId" className="block text-sm font-medium text-gray-700 mb-2">
                  Medicaid/Medicare ID
                </label>
                <input
                  type="text"
                  name="memberId"
                  id="memberId"
                  required
                  className="w-full px-4 py-3 border border-gray-300 rounded-lg focus:ring-2 focus:ring-green-500 focus:border-green-500"
                  placeholder="MCD123456789 or MCR987654321"
                />
              </div>
              <div>
                <label htmlFor="password" className="block text-sm font-medium text-gray-700 mb-2">
                  Password
                </label>
                <input
                  type="password"
                  name="password"
                  id="password"
                  required
                  className="w-full px-4 py-3 border border-gray-300 rounded-lg focus:ring-2 focus:ring-green-500 focus:border-green-500"
                  placeholder="Enter your password"
                />
              </div>
              <button
                type="submit"
                className="w-full bg-green-600 text-white py-3 px-4 rounded-lg hover:bg-green-700 transition-colors font-medium focus:ring-2 focus:ring-green-500 focus:ring-offset-2"
              >
                Sign In
              </button>
              <p className="text-center text-sm text-gray-600">
                Don't have an account?{' '}
                <button
                  type="button"
                  onClick={() => setIsSignup(true)}
                  className="text-green-600 hover:text-green-700 font-medium focus:outline-none focus:underline"
                >
                  Sign up
                </button>
              </p>
            </form>
          ) : (
            <form onSubmit={handleSignup} className="space-y-4">
              <div className="grid grid-cols-2 gap-4">
                <div>
                  <label htmlFor="firstName" className="block text-sm font-medium text-gray-700 mb-1">
                    First Name
                  </label>
                  <input
                    type="text"
                    name="firstName"
                    id="firstName"
                    required
                    className="w-full px-3 py-2 border border-gray-300 rounded-lg focus:ring-2 focus:ring-green-500 focus:border-green-500"
                    placeholder="John"
                  />
                </div>
                <div>
                  <label htmlFor="lastName" className="block text-sm font-medium text-gray-700 mb-1">
                    Last Name
                  </label>
                  <input
                    type="text"
                    name="lastName"
                    id="lastName"
                    required
                    className="w-full px-3 py-2 border border-gray-300 rounded-lg focus:ring-2 focus:ring-green-500 focus:border-green-500"
                    placeholder="Doe"
                  />
                </div>
              </div>
              <div>
                <label htmlFor="dob" className="block text-sm font-medium text-gray-700 mb-1">
                  Date of Birth
                </label>
                <input
                  type="date"
                  name="dob"
                  id="dob"
                  required
                  className="w-full px-3 py-2 border border-gray-300 rounded-lg focus:ring-2 focus:ring-green-500 focus:border-green-500"
                />
              </div>
              <div>
                <label htmlFor="memberId" className="block text-sm font-medium text-gray-700 mb-1">
                  Insurance ID
                </label>
                <input
                  type="text"
                  name="memberId"
                  id="memberId"
                  required
                  className="w-full px-3 py-2 border border-gray-300 rounded-lg focus:ring-2 focus:ring-green-500 focus:border-green-500"
                  placeholder="MCD/MCR + 9 digits"
                />
              </div>
              <div>
                <label htmlFor="phone" className="block text-sm font-medium text-gray-700 mb-1">
                  Phone (Optional)
                </label>
                <input
                  type="tel"
                  name="phone"
                  id="phone"
                  className="w-full px-3 py-2 border border-gray-300 rounded-lg focus:ring-2 focus:ring-green-500 focus:border-green-500"
                  placeholder="(555) 123-4567"
                />
              </div>
              <div>
                <label htmlFor="password" className="block text-sm font-medium text-gray-700 mb-1">
                  Password
                </label>
                <input
                  type="password"
                  name="password"
                  id="password"
                  required
                  minLength="6"
                  className="w-full px-3 py-2 border border-gray-300 rounded-lg focus:ring-2 focus:ring-green-500 focus:border-green-500"
                  placeholder="Minimum 6 characters"
                />
              </div>
              <button
                type="submit"
                className="w-full bg-green-600 text-white py-3 px-4 rounded-lg hover:bg-green-700 transition-colors font-medium focus:ring-2 focus:ring-green-500 focus:ring-offset-2"
              >
                Create Account
              </button>
              <p className="text-center text-sm text-gray-600">
                Already have an account?{' '}
                <button
                  type="button"
                  onClick={() => setIsSignup(false)}
                  className="text-green-600 hover:text-green-700 font-medium focus:outline-none focus:underline"
                >
                  Sign in
                </button>
              </p>
            </form>
          )}
          
          <div className="mt-6 pt-6 border-t border-gray-200">
            <p className="text-xs text-gray-500 text-center">
              Demo Accounts: MCD123456789 / MCR987654321 | Password: demo123
            </p>
          </div>
        </div>
      </div>
    );
  }

  const VitalsModal = () => (
    <div className="fixed inset-0 bg-black bg-opacity-50 flex items-center justify-center p-4 z-50">
      <div className="bg-white rounded-2xl p-6 w-full max-w-md">
        <h3 className="text-lg font-semibold mb-4">Update Vitals</h3>
        <form onSubmit={(e) => {
          e.preventDefault();
          const formData = new FormData(e.target);
          updateVitals({
            bloodSugar: parseInt(formData.get('bloodSugar')) || vitals.bloodSugar,
            bloodPressure: formData.get('bloodPressure') || vitals.bloodPressure,
            heartRate: parseInt(formData.get('heartRate')) || vitals.heartRate,
            weight: parseFloat(formData.get('weight')) || vitals.weight
          });
        }} className="space-y-4">
          <div>
            <label className="block text-sm font-medium text-gray-700 mb-1">Blood Sugar (mg/dL)</label>
            <input
              type="number"
              name="bloodSugar"
              defaultValue={vitals.bloodSugar}
              className="w-full px-3 py-2 border border-gray-300 rounded-lg focus:ring-2 focus:ring-green-500"
            />
          </div>
          <div>
            <label className="block text-sm font-medium text-gray-700 mb-1">Blood Pressure</label>
            <input
              type="text"
              name="bloodPressure"
              defaultValue={vitals.bloodPressure}
              placeholder="120/80"
              className="w-full px-3 py-2 border border-gray-300 rounded-lg focus:ring-2 focus:ring-green-500"
            />
          </div>
          <div>
            <label className="block text-sm font-medium text-gray-700 mb-1">Heart Rate (BPM)</label>
            <input
              type="number"
              name="heartRate"
              defaultValue={vitals.heartRate}
              className="w-full px-3 py-2 border border-gray-300 rounded-lg focus:ring-2 focus:ring-green-500"
            />
          </div>
          <div>
            <label className="block text-sm font-medium text-gray-700 mb-1">Weight (lbs)</label>
            <input
              type="number"
              name="weight"
              step="0.1"
              defaultValue={vitals.weight}
              className="w-full px-3 py-2 border border-gray-300 rounded-lg focus:ring-2 focus:ring-green-500"
            />
          </div>
          <div className="flex gap-3">
            <button
              type="button"
              onClick={() => setShowVitalsModal(false)}
              className="flex-1 px-4 py-2 border border-gray-300 rounded-lg hover:bg-gray-50 transition-colors"
            >
              Cancel
            </button>
            <button
              type="submit"
              className="flex-1 bg-green-600 text-white px-4 py-2 rounded-lg hover:bg-green-700 transition-colors"
            >
              Update
            </button>
          </div>
        </form>
      </div>
    </div>
  );

  const CrisisModal = () => (
    <div className="fixed inset-0 bg-black bg-opacity-50 flex items-center justify-center p-4 z-50">
      <div className="bg-white rounded-2xl p-6 w-full max-w-md">
        <div className="text-center">
          <AlertCircle className="w-12 h-12 text-red-500 mx-auto mb-4" />
          <h3 className="text-lg font-semibold mb-2">Crisis Support</h3>
          <p className="text-gray-600 mb-6">
            If you're experiencing a mental health crisis, help is available 24/7.
          </p>
        </div>
        <div className="space-y-3">
          <a
            href="tel:988"
            className="flex items-center justify-center w-full bg-red-600 text-white py-3 px-4 rounded-lg hover:bg-red-700 transition-colors"
          >
            <Phone className="w-4 h-4 mr-2" />
            Call 988 - Suicide & Crisis Lifeline
          </a>
          <a
            href="tel:911"
            className="flex items-center justify-center w-full bg-red-600 text-white py-3 px-4 rounded-lg hover:bg-red-700 transition-colors"
          >
            <Phone className="w-4 h-4 mr-2" />
            Call 911 - Emergency Services
          </a>
          <a
            href="sms:741741"
            className="flex items-center justify-center w-full bg-blue-600 text-white py-3 px-4 rounded-lg hover:bg-blue-700 transition-colors"
          >
            Text HOME to 741741 - Crisis Text Line
          </a>
        </div>
        <button
          onClick={() => setShowCrisisModal(false)}
          className="w-full mt-4 px-4 py-2 border border-gray-300 rounded-lg hover:bg-gray-50 transition-colors"
        >
          Close
        </button>
      </div>
    </div>
  );

  const renderHome = () => (
    <div className="space-y-6">
      <div className="bg-gradient-to-r from-green-500 to-emerald-600 rounded-2xl p-6 text-white">
        <div className="flex justify-between items-start">
          <div>
            <h2 className="text-xl font-bold">Welcome back, {currentUser.firstName}!</h2>
            <p className="text-green-100 mt-1">{currentUser.plan}</p>
            <p className="text-green-100 text-sm">ID: {currentUser.id}</p>
          </div>
          <div className="text-right">
            <div className="text-3xl font-bold">{healthScore}</div>
            <div className="text-green-100 text-sm">Health Score</div>
          </div>
        </div>
      </div>

      <div className="grid grid-cols-2 gap-4">
        <div className="bg-white rounded-xl p-4 shadow-sm border border-green-100">
          <div className="flex items-center justify-between">
            <div>
              <p className="text-2xl font-bold text-green-600">{vitals.bloodSugar}</p>
              <p className="text-gray-600 text-sm">Blood Sugar</p>
            </div>
            <Droplets className="w-8 h-8 text-green-500" />
          </div>
        </div>
        <div className="bg-white rounded-xl p-4 shadow-sm border border-green-100">
          <div className="flex items-center justify-between">
            <div>
              <p className="text-2xl font-bold text-green-600">{vitals.bloodPressure}</p>
              <p className="text-gray-600 text-sm">Blood Pressure</p>
            </div>
            <Heart className="w-8 h-8 text-green-500" />
          </div>
        </div>
        <div className="bg-white rounded-xl p-4 shadow-sm border border-green-100">
          <div className="flex items-center justify-between">
            <div>
              <p className="text-2xl font-bold text-green-600">{vitals.heartRate}</p>
              <p className="text-gray-600 text-sm">Heart Rate</p>
            </div>
            <Activity className="w-8 h-8 text-green-500" />
          </div>
        </div>
        <div className="bg-white rounded-xl p-4 shadow-sm border border-green-100">
          <div className="flex items-center justify-between">
            <div>
              <p className="text-2xl font-bold text-green-600">{vitals.weight}</p>
              <p className="text-gray-600 text-sm">Weight (lbs)</p>
            </div>
            <TrendingUp className="w-8 h-8 text-green-500" />
          </div>
        </div>
      </div>

      <div className="bg-white rounded-xl p-6 shadow-sm border border-green-100">
        <h3 className="font-semibold mb-3">AI Health Coach</h3>
        <p className="text-gray-700 mb-4">{getAISuggestion()}</p>
        <button
          onClick={() => setShowVitalsModal(true)}
          className="bg-green-600 text-white px-4 py-2 rounded-lg hover:bg-green-700 transition-colors w-full"
        >
          Update Vitals
        </button>
      </div>

      <div className="bg-white rounded-xl p-6 shadow-sm border border-green-100">
        <h3 className="font-semibold mb-4">Today's Medications</h3>
        <div className="space-y-3">
          {medications.slice(0, 3).map(med => (
            <div key={med.id} className="flex items-center justify-between p-3 bg-gray-50 rounded-lg">
              <div className="flex items-center">
                <div className={`w-3 h-3 rounded-full ${med.color} mr-3`}></div>
                <div>
                  <p className="font-medium">{med.name}</p>
                  <p className="text-sm text-gray-600">{med.dosage} at {med.time}</p>
                </div>
              </div>
              <div className="flex items-center">
                {med.taken ? (
                  <span className="text-green-600 text-sm font-medium">✓ Taken</span>
                ) : (
                  <button
                    onClick={() => takeMedication(med.id)}
                    className="bg-green-600 text-white px-3 py-1 rounded text-sm hover:bg-green-700 transition-colors"
                  >
                    Take
                  </button>
                )}
              </div>
            </div>
          ))}
        </div>
      </div>
    </div>
  );

  const renderWellness = () => (
    <div className="space-y-6">
      <div className="bg-white rounded-xl p-6 shadow-sm border border-green-100">
        <h3 className="font-semibold mb-4">How are you feeling today?</h3>
        <div className="space-y-4">
          {[
            { key: 'mood', label: 'Mood', icon: Smile, value: wellness.mood },
            { key: 'energy', label: 'Energy', icon: Zap, value: wellness.energy },
            { key: 'sleep', label: 'Sleep Quality', icon: Moon, value: wellness.sleep },
            { key: 'hydration', label: 'Hydration', icon: Droplets, value: wellness.hydration }
          ].map(({ key, label, icon: Icon, value }) => (
            <div key={key}>
              <div className="flex items-center justify-between mb-2">
                <div className="flex items-center">
                  <Icon className="w-5 h-5 text-green-600 mr-2" />
                  <label className="font-medium">{label}</label>
                </div>
                <span className="text-green-600 font-semibold">{value}/10</span>
              </div>
              <input
                type="range"
                min="1"
                max="10"
                value={value}
                onChange={(e) => updateWellness(key, parseInt(e.target.value))}
                className="w-full h-2 bg-green-200 rounded-lg appearance-none cursor-pointer slider"
                style={{
                  background: `linear-gradient(to right, #10b981 0%, #10b981 ${value * 10}%, #bbf7d0 ${value * 10}%, #bbf7d0 100%)`
                }}
              />
            </div>
          ))}
        </div>
      </div>

      <div className="bg-white rounded-xl p-6 shadow-sm border border-green-100">
        <h3 className="font-semibold mb-4">Mental Health Support</h3>
        {getRiskLevel() === 'high' && (
          <div className="bg-red-50 border border-red-200 rounded-lg p-4 mb-4">
            <div className="flex items-center">
              <AlertCircle className="w-5 h-5 text-red-500 mr-2" />
              <p className="text-red-700 font-medium">We notice you might be having a difficult time.</p>
            </div>
            <button
              onClick={() => setShowCrisisModal(true)}
              className="mt-2 bg-red-600 text-white px-4 py-2 rounded-lg hover:bg-red-700 transition-colors"
            >
              Get Crisis Support
            </button>
          </div>
        )}
        <div className="grid grid-cols-1 gap-3">
          <button
            onClick={() => setShowCrisisModal(true)}
            className="flex items-center p-3 text-left border border-gray-200 rounded-lg hover:bg-gray-50 transition-colors"
          >
            <Phone className="w-5 h-5 text-green-600 mr-3" />
            <div>
              <p className="font-medium">Crisis Support</p>
              <p className="text-sm text-gray-600">24/7 mental health resources</p>
            </div>
          </button>
          <button
            onClick={() => window.open('https://www.betterhelp.com', '_blank')}
            className="flex items-center p-3 text-left border border-gray-200 rounded-lg hover:bg-gray-50 transition-colors"
          >
            <Users className="w-5 h-5 text-green-600 mr-3" />
            <div>
              <p className="font-medium">Find a Therapist</p>
              <p className="text-sm text-gray-600">Professional counseling services</p>
            </div>
          </button>
        </div>
      </div>

      <div className="bg-white rounded-xl p-6 shadow-sm border border-green-100">
        <h3 className="font-semibold mb-4">Weekly Averages</h3>
        <div className="grid grid-cols-2 gap-4">
          <div className="text-center">
            <div className="text-2xl font-bold text-green-600">{((wellness.mood + wellness.energy) / 2).toFixed(1)}</div>
            <div className="text-gray-600 text-sm">Mental Health</div>
          </div>
          <div className="text-center">
            <div className="text-2xl font-bold text-green-600">{wellness.sleep}</div>
            <div className="text-gray-600 text-sm">Sleep Quality</div>
          </div>
        </div>
      </div>
    </div>
  );

  const renderMeds = () => (
    <div className="space-y-6">
      <div className="bg-white rounded-xl p-6 shadow-sm border border-green-100">
        <div className="flex items-center justify-between mb-4">
          <h3 className="font-semibold">Today's Schedule</h3>
          <div className="text-sm text-gray-600">{currentTime.toLocaleDateString()}</div>
        </div>
        <div className="space-y-3">
          {medications.map(med => (
            <div key={med.id} className="flex items-center justify-between p-4 border border-gray-200 rounded-lg">
              <div className="flex items-center">
                <div className={`w-4 h-4 rounded-full ${med.color} mr-4`}></div>
                <div>
                  <p className="font-medium">{med.name}</p>
                  <p className="text-sm text-gray-600">{med.dosage}</p>
                  <p className="text-xs text-gray-500">Scheduled: {med.time}</p>
                </div>
              </div>
              <div className="text-right">
                {med.taken ? (
                  <div className="text-green-600">
                    <p className="text-sm font-medium">✓ Completed</p>
                    <p className="text-xs">Pills left: {med.remaining}</p>
                  </div>
                ) : (
                  <div>
                    <button
                      onClick={() => takeMedication(med.id)}
                      className="bg-green-600 text-white px-4 py-2 rounded-lg hover:bg-green-700 transition-colors text-sm mb-1"
                    >
                      Mark Taken
                    </button>
                    <p className="text-xs text-gray-500">Pills left: {med.remaining}</p>
                  </div>
                )}
              </div>
            </div>
          ))}
        </div>
      </div>

      <div className="bg-white rounded-xl p-6 shadow-sm border border-green-100">
        <h3 className="font-semibold mb-4">Adherence Overview</h3>
        <div className="grid grid-cols-2 gap-4">
          {medications.map(med => (
            <div key={med.id} className="text-center p-3 bg-gray-50 rounded-lg">
              <div className="text-lg font-bold text-green-600">
                {Math.round(((med.total - med.remaining) / med.total) * 100)}%
              </div>
              <div className="text-sm text-gray-600">{med.name}</div>
            </div>
          ))}
        </div>
      </div>

      <div className="bg-white rounded-xl p-6 shadow-sm border border-green-100">
        <h3 className="font-semibold mb-4">Medication Reminders</h3>
        <div className="space-y-3">
          <div className="flex items-center justify-between p-3 bg-yellow-50 border border-yellow-200 rounded-lg">
            <div className="flex items-center">
              <Bell className="w-5 h-5 text-yellow-600 mr-3" />
              <div>
                <p className="font-medium">Evening Medications</p>
                <p className="text-sm text-gray-600">Reminder at 8:00 PM</p>
              </div>
            </div>
            <button className="text-green-600 hover:text-green-700">
              <Bell className="w-5 h-5" />
            </button>
          </div>
        </div>
      </div>
    </div>
  );

  const renderDoctor = () => (
    <div className="space-y-6">
      <div className="bg-white rounded-xl p-6 shadow-sm border border-green-100">
        <h3 className="font-semibold mb-4">Next Appointment</h3>
        <div className="flex items-center justify-between p-4 bg-blue-50 border border-blue-200 rounded-lg">
          <div className="flex items-center">
            <Calendar className="w-8 h-8 text-blue-600 mr-4" />
            <div>
              <p className="font-medium">Dr. Sarah Martinez</p>
              <p className="text-sm text-gray-600">Primary Care Physician</p>
              <p className="text-sm text-blue-600">October 15, 2024 at 2:30 PM</p>
            </div>
          </div>
          <button className="bg-blue-600 text-white px-4 py-2 rounded-lg hover:bg-blue-700 transition-colors">
            Join Telehealth
          </button>
        </div>
      </div>

      <div className="bg-white rounded-xl p-6 shadow-sm border border-green-100">
        <h3 className="font-semibold mb-4">Your Coverage</h3>
        <div className="space-y-3">
          <div className="flex justify-between items-center p-3 bg-gray-50 rounded-lg">
            <span className="font-medium">Annual Deductible</span>
            <span className="text-green-600">$850 / $1,500</span>
          </div>
          <div className="flex justify-between items-center p-3 bg-gray-50 rounded-lg">
            <span className="font-medium">Prescription Copay</span>
            <span className="text-green-600">$5 Generic, $25 Brand</span>
          </div>
          <div className="flex justify-between items-center p-3 bg-gray-50 rounded-lg">
            <span className="font-medium">Specialist Visits</span>
            <span className="text-green-600">$40 Copay</span>
          </div>
        </div>
      </div>

      <div className="bg-white rounded-xl p-6 shadow-sm border border-green-100">
        <h3 className="font-semibold mb-4">Quick Actions</h3>
        <div className="grid grid-cols-1 gap-3">
          <button
            onClick={() => alert('Scheduling appointment...')}
            className="flex items-center p-3 text-left border border-gray-200 rounded-lg hover:bg-gray-50 transition-colors"
          >
            <Calendar className="w-5 h-5 text-green-600 mr-3" />
            <div>
              <p className="font-medium">Schedule Appointment</p>
              <p className="text-sm text-gray-600">Book with your care team</p>
            </div>
          </button>
          <button
            onClick={() => alert('Exporting health summary...')}
            className="flex items-center p-3 text-left border border-gray-200 rounded-lg hover:bg-gray-50 transition-colors"
          >
            <Download className="w-5 h-5 text-green-600 mr-3" />
            <div>
              <p className="font-medium">Export Health Summary</p>
              <p className="text-sm text-gray-600">PDF report for your doctor</p>
            </div>
          </button>
          <button
            onClick={() => window.location.href = 'tel:+15551234567'}
            className="flex items-center p-3 text-left border border-gray-200 rounded-lg hover:bg-gray-50 transition-colors"
          >
            <Phone className="w-5 h-5 text-green-600 mr-3" />
            <div>
              <p className="font-medium">Call Your Doctor</p>
              <p className="text-sm text-gray-600">(555) 123-4567</p>
            </div>
          </button>
        </div>
      </div>

      <div className="bg-white rounded-xl p-6 shadow-sm border border-green-100">
        <h3 className="font-semibold mb-4">Emergency Contacts</h3>
        <div className="space-y-2">
          <button
            onClick={() => window.location.href = 'tel:911'}
            className="w-full flex items-center justify-center bg-red-600 text-white py-3 px-4 rounded-lg hover:bg-red-700 transition-colors"
          >
            <Phone className="w-4 h-4 mr-2" />
            Emergency - Call 911
          </button>
          <button
            onClick={() => window.location.href = 'tel:+15551234567'}
            className="w-full flex items-center justify-center bg-blue-600 text-white py-3 px-4 rounded-lg hover:bg-blue-700 transition-colors"
          >
            <Phone className="w-4 h-4 mr-2" />
            After-Hours Nurse Line
          </button>
        </div>
      </div>
    </div>
  );

  return (
    <div className="min-h-screen bg-gradient-to-br from-green-50 to-emerald-100">
      <div className="max-w-md mx-auto bg-white min-h-screen">
        <div className="bg-gradient-to-r from-green-500 to-emerald-600 text-white p-4">
          <div className="flex items-center justify-between">
            <div className="flex items-center">
              <Heart className="w-8 h-8 mr-3" />
              <div>
                <h1 className="font-bold text-lg">MedBuddy</h1>
                <p className="text-green-100 text-sm">{currentTime.toLocaleTimeString()}</p>
              </div>
            </div>
            <button
              onClick={() => setCurrentUser(null)}
              className="bg-green-600 hover:bg-green-700 px-3 py-1 rounded-lg text-sm transition-colors"
            >
              Sign Out
            </button>
          </div>
        </div>

        <div className="p-4 pb-20">
          {activeTab === 'home' && renderHome()}
          {activeTab === 'wellness' && renderWellness()}
          {activeTab === 'meds' && renderMeds()}
          {activeTab === 'doctor' && renderDoctor()}
        </div>

        <div className="fixed bottom-0 left-1/2 transform -translate-x-1/2 w-full max-w-md bg-white border-t border-gray-200 px-4 py-2">
          <div className="grid grid-cols-4 gap-1">
            {[
              { id: 'home', icon: Activity, label: 'Home' },
              { id: 'wellness', icon: Smile, label: 'Wellness' },
              { id: 'meds', icon: Pill, label: 'Meds' },
              { id: 'doctor', icon: UserCheck, label: 'Doctor' }
            ].map(({ id, icon: Icon, label }) => (
              <button
                key={id}
                onClick={() => setActiveTab(id)}
                className={`flex flex-col items-center py-2 px-1 rounded-lg transition-colors ${
                  activeTab === id
                    ? 'bg-green-100 text-green-600'
                    : 'text-gray-400 hover:text-gray-600'
                }`}
              >
                <Icon className="w-6 h-6 mb-1" />
                <span className="text-xs font-medium">{label}</span>
              </button>
            ))}
          </div>
        </div>

        {showVitalsModal && <VitalsModal />}
        {showCrisisModal && <CrisisModal />}
      </div>
    </div>
  );
};

export default MedBuddy;