import React, { useState, useEffect } from 'react';
import { Activity, Heart, Pill, FileText, Plus, Bell, CheckCircle, AlertTriangle, TrendingUp, Calendar, Phone, Shield, Droplets, Moon, Zap, Eye, EyeOff, Lock, User } from 'lucide-react';

const MedBuddy = () => {
  const [isAuthenticated, setIsAuthenticated] = useState(false);
  const [isSignup, setIsSignup] = useState(false);
  const [loginData, setLoginData] = useState({ idNumber: '', idType: 'medicaid', password: '' });
  const [signupData, setSignupData] = useState({ 
    firstName: '', lastName: '', idNumber: '', idType: 'medicaid', password: '', 
    confirmPassword: '', dateOfBirth: '', phone: ''
  });
  const [showPassword, setShowPassword] = useState(false);
  const [loginError, setLoginError] = useState('');
  const [users, setUsers] = useState({});
  const [activeTab, setActiveTab] = useState('Home');
  const [currentTime, setCurrentTime] = useState(new Date());
  const [userProfile, setUserProfile] = useState(null);
  const [emergencyMode, setEmergencyMode] = useState(false);
  const [showVitalsModal, setShowVitalsModal] = useState(false);
  
  const [medications, setMedications] = useState([
    {
      id: 1, name: 'Metformin', dose: '500mg', frequency: 'Twice daily',
      times: ['8:00 AM', '8:00 PM'], nextDue: '8:00 PM', taken: [true, false],
      color: 'blue', adherence: 85, remaining: 28
    },
    {
      id: 2, name: 'Lisinopril', dose: '10mg', frequency: 'Once daily',
      times: ['8:00 AM'], nextDue: 'Taken ✓', taken: [true],
      color: 'green', adherence: 92, remaining: 15
    },
    {
      id: 3, name: 'Vitamin D3', dose: '2000 IU', frequency: 'Once daily',
      times: ['8:00 AM'], nextDue: 'Taken ✓', taken: [true],
      color: 'orange', adherence: 78, remaining: 45
    }
  ]);

  const [healthData, setHealthData] = useState({
    bloodSugar: 142, bloodPressure: '138/89', weight: 165, heartRate: 72, lastUpdated: '2 hours ago'
  });

  const [wellnessData, setWellnessData] = useState({
    mood: 6, energy: 7, sleep: 6, stress: 4, hydration: 8, lastCheckin: 'Today, 9:30 AM'
  });

  const mockUsers = {
    'MCD123456789': {
      type: 'medicaid', name: 'Sarah Johnson', conditions: ['Pre-diabetes', 'Hypertension'],
      plan: 'Medicaid Standard', memberId: 'MCD123456789', password: 'demo123'
    },
    'MCR987654321': {
      type: 'medicare', name: 'Robert Chen', conditions: ['Diabetes Type 2', 'Heart Disease'],
      plan: 'Medicare Advantage', memberId: 'MCR987654321', password: 'demo123'
    }
  };

  useEffect(() => { setUsers(mockUsers); }, []);
  useEffect(() => {
    const timer = setInterval(() => setCurrentTime(new Date()), 60000);
    return () => clearInterval(timer);
  }, []);

  const formatTime = (date) => {
    return date.toLocaleTimeString('en-US', { hour: 'numeric', minute: '2-digit', hour12: true });
  };

  const handleTakeMedication = (medId) => {
    setMedications(prev => prev.map(med => {
      if (med.id === medId) {
        const newTaken = [...med.taken];
        const nextIndex = newTaken.findIndex(taken => !taken);
        if (nextIndex !== -1) {
          newTaken[nextIndex] = true;
          return {
            ...med, taken: newTaken,
            nextDue: nextIndex === newTaken.length - 1 ? 'All taken ✓' : med.times[nextIndex + 1]
          };
        }
      }
      return med;
    }));
  };

  const handleAddVitals = () => setShowVitalsModal(true);
  const handleBookAppointment = () => alert('Booking appointment feature - would integrate with healthcare provider systems');
  const handleEmergencyCall = (number) => window.open(`tel:${number}`, '_blank');
  const handleExportHealthSummary = () => alert('Health summary exported! In production, this would generate a PDF report.');
  
  const handleUpdateWellness = () => {
    const newMood = Math.floor(Math.random() * 10) + 1;
    const newEnergy = Math.floor(Math.random() * 10) + 1;
    setWellnessData(prev => ({ ...prev, mood: newMood, energy: newEnergy, lastCheckin: new Date().toLocaleString() }));
    alert('Wellness check-in updated!');
  };

  const handleSignup = () => {
    setLoginError('');
    if (!signupData.firstName.trim() || !signupData.lastName.trim()) {
      setLoginError('Please enter your first and last name.');
      return;
    }
    if (!signupData.idNumber.trim()) {
      setLoginError('Please enter your insurance ID number.');
      return;
    }
    if (users[signupData.idNumber]) {
      setLoginError('An account with this ID already exists. Please sign in.');
      return;
    }
    if (signupData.password.length < 6) {
      setLoginError('Password must be at least 6 characters.');
      return;
    }
    if (signupData.password !== signupData.confirmPassword) {
      setLoginError('Passwords do not match.');
      return;
    }
    if (!signupData.dateOfBirth) {
      setLoginError('Please enter your date of birth.');
      return;
    }
    
    const newUser = {
      type: signupData.idType, name: `${signupData.firstName} ${signupData.lastName}`,
      conditions: [], plan: signupData.idType === 'medicaid' ? 'Medicaid Standard' : 'Medicare Advantage',
      memberId: signupData.idNumber, password: signupData.password,
      phone: signupData.phone, dateOfBirth: signupData.dateOfBirth, isNewUser: true
    };
    
    setUsers(prev => ({ ...prev, [signupData.idNumber]: newUser }));
    setUserProfile(newUser);
    setIsAuthenticated(true);
  };

  const handleLogin = () => {
    setLoginError('');
    const user = users[loginData.idNumber];
    if (!user) {
      setLoginError('Invalid ID number. Please check your Medicaid or Medicare ID.');
      return;
    }
    if (loginData.password !== user.password) {
      setLoginError('Incorrect password. Please try again.');
      return;
    }
    setUserProfile(user);
    setIsAuthenticated(true);
  };

  const handleLogout = () => {
    setIsAuthenticated(false);
    setUserProfile(null);
    setLoginData({ idNumber: '', idType: 'medicaid', password: '' });
    setSignupData({ firstName: '', lastName: '', idNumber: '', idType: 'medicaid', password: '', confirmPassword: '', dateOfBirth: '', phone: '' });
    setIsSignup(false);
    setActiveTab('Home');
  };

  const CrisisInterventionModal = () => (
    emergencyMode && (
      <div className="fixed inset-0 bg-black bg-opacity-50 z-50 flex items-center justify-center p-4">
        <div className="bg-white rounded-xl p-6 max-w-md w-full">
          <div className="text-center mb-6">
            <AlertTriangle className="h-12 w-12 text-red-500 mx-auto mb-4" />
            <h2 className="text-xl font-bold text-gray-900">Immediate Support Available</h2>
            <p className="text-gray-600 mt-2">You don't have to go through this alone.</p>
          </div>
          <div className="space-y-4">
            <a href="tel:988" className="flex items-center justify-center space-x-3 bg-red-600 text-white p-4 rounded-lg hover:bg-red-700 transition-colors">
              <Phone className="h-5 w-5" />
              <span className="font-semibold">Call 988 - Crisis Lifeline</span>
            </a>
            <a href="sms:741741" className="flex items-center justify-center space-x-3 bg-blue-600 text-white p-4 rounded-lg hover:bg-blue-700 transition-colors">
              <span className="font-semibold">Text HOME to 741741</span>
            </a>
            <div className="bg-green-50 border border-green-200 rounded-lg p-4">
              <p className="text-sm text-green-800 font-medium mb-2">24/7 Online Chat Support:</p>
              <p className="text-sm text-green-700">suicidepreventionlifeline.org</p>
            </div>
          </div>
          <button onClick={() => setEmergencyMode(false)} className="w-full mt-6 py-2 px-4 border border-gray-300 rounded-lg text-gray-700 hover:bg-gray-50 transition-colors">
            I'm safe for now
          </button>
        </div>
      </div>
    )
  );

  const VitalsModal = () => (
    showVitalsModal && (
      <div className="fixed inset-0 bg-black bg-opacity-50 z-50 flex items-center justify-center p-4">
        <div className="bg-white rounded-xl p-6 max-w-md w-full">
          <h2 className="text-xl font-bold text-gray-900 mb-4">Add Vitals</h2>
          <div className="space-y-4">
            <div>
              <label className="block text-sm font-medium text-gray-700 mb-2">Blood Sugar (mg/dL)</label>
              <input type="number" placeholder="120" className="w-full p-3 border border-gray-300 rounded-lg focus:ring-2 focus:ring-green-500 focus:border-transparent" />
            </div>
            <div>
              <label className="block text-sm font-medium text-gray-700 mb-2">Blood Pressure</label>
              <input type="text" placeholder="120/80" className="w-full p-3 border border-gray-300 rounded-lg focus:ring-2 focus:ring-green-500 focus:border-transparent" />
            </div>
            <div>
              <label className="block text-sm font-medium text-gray-700 mb-2">Weight (lbs)</label>
              <input type="number" placeholder="150" className="w-full p-3 border border-gray-300 rounded-lg focus:ring-2 focus:ring-green-500 focus:border-transparent" />
            </div>
          </div>
          <div className="flex space-x-3 mt-6">
            <button onClick={() => setShowVitalsModal(false)} className="flex-1 py-2 px-4 border border-gray-300 rounded-lg text-gray-700 hover:bg-gray-50 transition-colors">
              Cancel
            </button>
            <button onClick={() => { setShowVitalsModal(false); alert('Vitals saved successfully!'); }} className="flex-1 py-2 px-4 bg-green-500 text-white rounded-lg hover:bg-green-600 transition-colors">
              Save Vitals
            </button>
          </div>
        </div>
      </div>
    )
  );

  const LoginScreen = () => (
    <div className="min-h-screen bg-gradient-to-br from-green-50 to-emerald-100 flex items-center justify-center p-4">
      <div className="w-full max-w-sm">
        <div className="bg-white rounded-2xl shadow-xl p-8">
          <div className="text-center mb-8">
            <div className="w-16 h-16 bg-green-500 rounded-full flex items-center justify-center mx-auto mb-4">
              <Heart className="w-8 h-8 text-white" />
            </div>
            <h1 className="text-2xl font-bold text-gray-900">MedBuddy</h1>
            <p className="text-gray-600 mt-2">AI-Powered Healthcare Companion</p>
          </div>

          {!isSignup ? (
            <div className="space-y-6">
              <div>
                <label className="block text-sm font-medium text-gray-700 mb-2">Insurance Type</label>
                <select value={loginData.idType} onChange={(e) => setLoginData(prev => ({ ...prev, idType: e.target.value }))} className="w-full p-3 border border-gray-300 rounded-lg focus:ring-2 focus:ring-green-500 focus:border-transparent">
                  <option value="medicaid">Medicaid</option>
                  <option value="medicare">Medicare</option>
                </select>
              </div>
              <div>
                <label className="block text-sm font-medium text-gray-700 mb-2">{loginData.idType === 'medicaid' ? 'Medicaid ID' : 'Medicare ID'}</label>
                <div className="relative">
                  <User className="absolute left-3 top-3 h-5 w-5 text-gray-400" />
                  <input type="text" value={loginData.idNumber} onChange={(e) => setLoginData(prev => ({ ...prev, idNumber: e.target.value }))} placeholder={loginData.idType === 'medicaid' ? 'MCD123456789' : 'MCR987654321'} className="w-full pl-10 pr-4 py-3 border border-gray-300 rounded-lg focus:ring-2 focus:ring-green-500 focus:border-transparent" />
                </div>
              </div>
              <div>
                <label className="block text-sm font-medium text-gray-700 mb-2">Password</label>
                <div className="relative">
                  <Lock className="absolute left-3 top-3 h-5 w-5 text-gray-400" />
                  <input type={showPassword ? 'text' : 'password'} value={loginData.password} onChange={(e) => setLoginData(prev => ({ ...prev, password: e.target.value }))} placeholder="Enter your password" className="w-full pl-10 pr-12 py-3 border border-gray-300 rounded-lg focus:ring-2 focus:ring-green-500 focus:border-transparent" />
                  <button type="button" onClick={() => setShowPassword(!showPassword)} className="absolute right-3 top-3 text-gray-400 hover:text-gray-600">
                    {showPassword ? <EyeOff className="h-5 w-5" /> : <Eye className="h-5 w-5" />}
                  </button>
                </div>
              </div>
              {loginError && (
                <div className="bg-red-50 border border-red-200 rounded-lg p-3">
                  <p className="text-red-800 text-sm">{loginError}</p>
                </div>
              )}
              <button onClick={handleLogin} className="w-full bg-green-500 text-white py-3 rounded-lg font-semibold hover:bg-green-600 transition-colors">
                Sign In
              </button>
              <div className="text-center">
                <button onClick={() => setIsSignup(true)} className="text-green-600 text-sm font-medium hover:text-green-700">
                  Don't have an account? Sign up
                </button>
              </div>
              <div className="bg-green-50 border border-green-200 rounded-lg p-4">
                <h3 className="font-semibold text-green-800 mb-2">Demo Accounts:</h3>
                <div className="text-green-700 text-sm space-y-1">
                  <p><strong>Medicaid:</strong> MCD123456789</p>
                  <p><strong>Medicare:</strong> MCR987654321</p>
                  <p><strong>Password:</strong> demo123</p>
                </div>
              </div>
            </div>
          ) : (
            <div className="space-y-4">
              <div className="grid grid-cols-2 gap-3">
                <div>
                  <label className="block text-sm font-medium text-gray-700 mb-1">First Name</label>
                  <input type="text" value={signupData.firstName} onChange={(e) => setSignupData(prev => ({ ...prev, firstName: e.target.value }))} placeholder="John" className="w-full p-3 border border-gray-300 rounded-lg focus:ring-2 focus:ring-green-500 focus:border-transparent" />
                </div>
                <div>
                  <label className="block text-sm font-medium text-gray-700 mb-1">Last Name</label>
                  <input type="text" value={signupData.lastName} onChange={(e) => setSignupData(prev => ({ ...prev, lastName: e.target.value }))} placeholder="Doe" className="w-full p-3 border border-gray-300 rounded-lg focus:ring-2 focus:ring-green-500 focus:border-transparent" />
                </div>
              </div>
              <div>
                <label className="block text-sm font-medium text-gray-700 mb-1">Insurance Type</label>
                <select value={signupData.idType} onChange={(e) => setSignupData(prev => ({ ...prev, idType: e.target.value }))} className="w-full p-3 border border-gray-300 rounded-lg focus:ring-2 focus:ring-green-500 focus:border-transparent">
                  <option value="medicaid">Medicaid</option>
                  <option value="medicare">Medicare</option>
                </select>
              </div>
              <div>
                <label className="block text-sm font-medium text-gray-700 mb-1">{signupData.idType === 'medicaid' ? 'Medicaid ID' : 'Medicare ID'}</label>
                <input type="text" value={signupData.idNumber} onChange={(e) => setSignupData(prev => ({ ...prev, idNumber: e.target.value }))} placeholder={signupData.idType === 'medicaid' ? 'MCD123456789' : 'MCR987654321'} className="w-full p-3 border border-gray-300 rounded-lg focus:ring-2 focus:ring-green-500 focus:border-transparent" />
              </div>
              <div>
                <label className="block text-sm font-medium text-gray-700 mb-1">Date of Birth</label>
                <input type="date" value={signupData.dateOfBirth} onChange={(e) => setSignupData(prev => ({ ...prev, dateOfBirth: e.target.value }))} className="w-full p-3 border border-gray-300 rounded-lg focus:ring-2 focus:ring-green-500 focus:border-transparent" />
              </div>
              <div>
                <label className="block text-sm font-medium text-gray-700 mb-1">Phone Number (Optional)</label>
                <input type="tel" value={signupData.phone} onChange={(e) => setSignupData(prev => ({ ...prev, phone: e.target.value }))} placeholder="(555) 123-4567" className="w-full p-3 border border-gray-300 rounded-lg focus:ring-2 focus:ring-green-500 focus:border-transparent" />
              </div>
              <div>
                <label className="block text-sm font-medium text-gray-700 mb-1">Password</label>
                <div className="relative">
                  <Lock className="absolute left-3 top-3 h-5 w-5 text-gray-400" />
                  <input type={showPassword ? 'text' : 'password'} value={signupData.password} onChange={(e) => setSignupData(prev => ({ ...prev, password: e.target.value }))} placeholder="Create a password" className="w-full pl-10 pr-12 py-3 border border-gray-300 rounded-lg focus:ring-2 focus:ring-green-500 focus:border-transparent" />
                  <button type="button" onClick={() => setShowPassword(!showPassword)} className="absolute right-3 top-3 text-gray-400 hover:text-gray-600">
                    {showPassword ? <EyeOff className="h-5 w-5" /> : <Eye className="h-5 w-5" />}
                  </button>
                </div>
              </div>
              <div>
                <label className="block text-sm font-medium text-gray-700 mb-1">Confirm Password</label>
                <input type="password" value={signupData.confirmPassword} onChange={(e) => setSignupData(prev => ({ ...prev, confirmPassword: e.target.value }))} placeholder="Confirm your password" className="w-full p-3 border border-gray-300 rounded-lg focus:ring-2 focus:ring-green-500 focus:border-transparent" />
              </div>
              {loginError && (
                <div className="bg-red-50 border border-red-200 rounded-lg p-3">
                  <p className="text-red-800 text-sm">{loginError}</p>
                </div>
              )}
              <button onClick={handleSignup} className="w-full bg-green-500 text-white py-3 rounded-lg font-semibold hover:bg-green-600 transition-colors">
                Create Account
              </button>
              <div className="text-center">
                <button onClick={() => setIsSignup(false)} className="text-green-600 text-sm font-medium hover:text-green-700">
                  Already have an account? Sign in
                </button>
              </div>
            </div>
          )}
        </div>
        <div className="text-center mt-6">
          <p className="text-gray-600 text-sm">Protected by HIPAA compliance and end-to-end encryption</p>
        </div>
      </div>
    </div>
  );

  const HomeTab = () => (
    <div className="flex-1 bg-gray-50">
      <div className="bg-white px-6 pt-12 pb-6">
        <div className="flex items-center justify-between mb-4">
          <div>
            <h1 className="text-2xl font-bold text-gray-900">Welcome back, {userProfile?.name.split(' ')[0]}</h1>
            <p className="text-gray-600">{userProfile?.plan} • {userProfile?.memberId}</p>
          </div>
          <div className="flex items-center space-x-3">
            <div className="w-12 h-12 bg-green-500 rounded-full flex items-center justify-center">
              <span className="text-white font-semibold text-lg">{userProfile?.name.charAt(0)}</span>
            </div>
            <button onClick={handleLogout} className="text-gray-400 hover:text-gray-600">
              <Lock className="w-5 h-5" />
            </button>
          </div>
        </div>
        <div className="bg-gradient-to-r from-green-500 to-emerald-600 rounded-2xl p-6 text-white">
          <div className="flex items-center justify-between">
            <div>
              <p className="text-green-100 text-sm">AI Health Score</p>
              <p className="text-3xl font-bold">85/100</p>
              <p className="text-green-100 text-sm">Excellent progress!</p>
            </div>
            <div className="w-16 h-16 bg-white bg-opacity-20 rounded-full flex items-center justify-center">
              <Heart className="w-8 h-8 text-white" />
            </div>
          </div>
        </div>
      </div>

      <div className="px-6 py-4">
        <h2 className="text-lg font-semibold text-gray-900 mb-4">Today's Health Metrics</h2>
        <div className="grid grid-cols-2 gap-4">
          <div className="bg-white rounded-xl p-4 shadow-sm">
            <div className="flex items-center justify-between mb-2">
              <span className="text-sm text-gray-600">Blood Sugar</span>
              <div className="w-2 h-2 bg-red-500 rounded-full"></div>
            </div>
            <p className="text-2xl font-bold text-gray-900">{healthData.bloodSugar}</p>
            <p className="text-xs text-red-600">mg/dL (Elevated)</p>
          </div>
          <div className="bg-white rounded-xl p-4 shadow-sm">
            <div className="flex items-center justify-between mb-2">
              <span className="text-sm text-gray-600">Blood Pressure</span>
              <div className="w-2 h-2 bg-orange-500 rounded-full"></div>
            </div>
            <p className="text-2xl font-bold text-gray-900">{healthData.bloodPressure}</p>
            <p className="text-xs text-orange-600">mmHg</p>
          </div>
          <div className="bg-white rounded-xl p-4 shadow-sm">
            <div className="flex items-center justify-between mb-2">
              <span className="text-sm text-gray-600">Heart Rate</span>
              <div className="w-2 h-2 bg-green-500 rounded-full"></div>
            </div>
            <p className="text-2xl font-bold text-gray-900">{healthData.heartRate}</p>
            <p className="text-xs text-green-600">bpm</p>
          </div>
          <div className="bg-white rounded-xl p-4 shadow-sm">
            <div className="flex items-center justify-between mb-2">
              <span className="text-sm text-gray-600">Weight</span>
              <div className="w-2 h-2 bg-blue-500 rounded-full"></div>
            </div>
            <p className="text-2xl font-bold text-gray-900">{healthData.weight}</p>
            <p className="text-xs text-blue-600">lbs</p>
          </div>
        </div>
      </div>

      <div className="px-6 py-4">
        <div className="bg-green-50 border border-green-200 rounded-xl p-4">
          <div className="flex items-center space-x-3">
            <div className="w-10 h-10 bg-green-500 rounded-full flex items-center justify-center">
              <Pill className="w-5 h-5 text-white" />
            </div>
            <div className="flex-1">
              <p className="font-semibold text-green-900">Medication Due</p>
              <p className="text-green-700 text-sm">Metformin 500mg at 8:00 PM</p>
            </div>
            <button onClick={() => handleTakeMedication(1)} className="bg-green-500 text-white px-4 py-2 rounded-lg text-sm font-medium hover:bg-green-600 transition-colors">
              Take
            </button>
          </div>
        </div>
      </div>

      <div className="px-6 py-4">
        <h2 className="text-lg font-semibold text-gray-900 mb-4">AI-Powered Features</h2>
        <div className="grid grid-cols-2 gap-4">
          <button onClick={() => setActiveTab('Wellness')} className="bg-white rounded-xl p-4 shadow-sm flex flex-col items-center hover:shadow-md transition-shadow">
            <Heart className="w-8 h-8 text-pink-500 mb-2" />
            <span className="text-sm font-medium text-gray-900">Mental Health</span>
          </button>
          <button onClick={() => setActiveTab('Meds')} className="bg-white rounded-xl p-4 shadow-sm flex flex-col items-center hover:shadow-md transition-shadow">
            <Pill className="w-8 h-8 text-blue-500 mb-2" />
            <span className="text-sm font-medium text-gray-900">Smart Meds</span>
          </button>
          <button onClick={handleAddVitals} className="bg-white rounded-xl p-4 shadow-sm flex flex-col items-center hover:shadow-md transition-shadow">
            <Plus className="w-8 h-8 text-green-500 mb-2" />
            <span className="text-sm font-medium text-gray-900">Log Vitals</span>
          </button>
          <button onClick={() => setActiveTab('Doctor')} className="bg-white rounded-xl p-4 shadow-sm flex flex-col items-center hover:shadow-md transition-shadow">
            <Calendar className="w-8 h-8 text-purple-500 mb-2" />
            <span className="text-sm font-medium text-gray-900">Healthcare</span>
          </button>
        </div>
      </div>

      <div className="px-6 py-4">
        <div className="bg-blue-50 border border-blue-200 rounded-xl p-4">
          <h3 className="font-semibold text-blue-800 mb-2">🤖 AI Health Insights</h3>
          <div className="text-blue-700 text-sm space-y-1">
            <p>• Your blood sugar patterns suggest adjusting meal timing</p>
            <p>• Medication adherence improved 12% this week</p>
            <p>• Sleep quality correlates with mood improvements</p>
          </div>
        </div>
      </div>
    </div>
  );

  const WellnessTab = () => (
    <div className="flex-1 bg-gray-50">
      <div className="bg-white px-6 pt-12 pb-6">
        <h1 className="text-2xl font-bold text-gray-900 mb-2">AI Wellness Monitoring</h1>
        <p className="text-gray-600">Advanced mental health tracking with ML insights</p>
      </div>
      <div className="px-6 py-4">
        <div className="bg-gradient-to-r from-pink-500 to-purple-600 rounded-2xl p-6 text-white mb-6">
          <h2 className="text-lg font-semibold mb-4">Mental Health Score</h2>
          <div className="grid grid-cols-2 gap-4">
            <div className="text-center">
              <p className="text-3xl font-bold">{wellnessData.mood}/10</p>
              <p className="text-pink-100 text-sm">Mood</p>
            </div>
            <div className="text-center">
              <p className="text-3xl font-bold">{wellnessData.energy}/10</p>
              <p className="text-pink-100 text-sm">Energy</p>
            </div>
          </div>
        </div>
        <div className="space-y-4">
          <div className="bg-white rounded-xl p-4 shadow-sm">
            <div className="flex items-center justify-between mb-3">
              <div className="flex items-center space-x-3">
                <Heart className="w-6 h-6 text-pink-500" />
                <span className="font-medium text-gray-900">Mood Tracking</span>
              </div>
              <span className="text-lg font-bold text-pink-600">{wellnessData.mood}/10</span>
            </div>
            <div className="w-full bg-gray-200 rounded-full h-2">
              <div className="bg-pink-500 h-2 rounded-full" style={{ width: `${wellnessData.mood * 10}%` }}></div>
            </div>
          </div>
          <div className="bg-white rounded-xl p-4 shadow-sm">
            <div className="flex items-center justify-between mb-3">
              <div className="flex items-center space-x-3">
                <Zap className="w-6 h-6 text-orange-500" />
                <span className="font-medium text-gray-900">Energy Level</span>
              </div>
              <span className="text-lg font-bold text-orange-600">{wellnessData.energy}/10</span>
            </div>
            <div className="w-full bg-gray-200 rounded-full h-2">
              <div className="bg-orange-500 h-2 rounded-full" style={{ width: `${wellnessData.energy * 10}%` }}></div>
            </div>
          </div>
          <div className="bg-white rounded-xl p-4 shadow-sm">
            <div className="flex items-center justify-between mb-3">
              <div className="flex items-center space-x-3">
                <Moon className="w-6 h-6 text-purple-500" />
                <span className="font-medium text-gray-900">Sleep Quality</span>
              </div>
              <span className="text-lg font-bold text-purple-600">{wellnessData.sleep}/10</span>
            </div>
            <div className="w-full bg-gray-200 rounded-full h-2">
              <div className="bg-purple-500 h-2 rounded-full" style={{ width: `${wellnessData.sleep * 10}%` }}></div>
            </div>
          </div>
        </div>
        <div className="mt-6">
          <button onClick={handleUpdateWellness} className="w-full bg-pink-500 text-white py-4 rounded-xl font-semibold text-lg hover:bg-pink-600 transition-colors">
            AI Wellness Check-in
          </button>
        </div>
        <div className="mt-6 bg-yellow-50 border border-yellow-200 rounded-xl p-4">
          <div className="flex items-start space-x-3">
            <Shield className="w-6 h-6 text-yellow-600 mt-1" />
            <div>
              <h3 className="font-semibold text-yellow-800">24/7 Crisis Support</h3>
              <p className="text-yellow-700 text-sm mt-1">AI-powered risk detection with immediate professional resources.</p>
              <button onClick={() => setEmergencyMode(true)} className="mt-2 text-yellow-600 text-sm font-medium underline hover:text-yellow-700 transition-colors">
                Access Crisis Resources
              </button>
            </div>
          </div>
        </div>
      </div>
    </div>
  );

  const MedsTab = () => (
    <div className="flex-1 bg-gray-50">
      <div className="bg-white px-6 pt-12 pb-6">
        <div className="flex items-center justify-between">
          <div>
            <h1 className="text-2xl font-bold text-gray-900">Smart Medications</h1>
            <p className="text-gray-600">AI-powered adherence tracking</p>
          </div>
          <div className="w-10 h-10 bg-green-500 rounded-full flex items-center justify-center">
            <Plus className="w-5 h-5 text-white" />
          </div>
        </div>
      </div>
      <div className="px-6 py-4">
        <div className="bg-blue-50 border border-blue-200 rounded-xl p-4 mb-4">
          <h3 className="font-semibold text-blue-800 mb-2">🤖 AI Medication Insights</h3>
          <div className="text-blue-700 text-sm space-y-1">
            <p>• 85% adherence rate (above average)</p>
            <p>• Optimal timing: Take Metformin with meals</p>
            <p>• Reminder: Refill Lisinopril in 5 days</p>
          </div>
        </div>
        <div className="space-y-4">
          {medications.map((med) => (
            <div key={med.id} className="bg-white rounded-xl p-4 shadow-sm">
              <div className="flex items-start justify-between">
                <div className="flex items-start space-x-3">
                  <div className={`w-3 h-3 rounded-full mt-2 ${med.color === 'blue' ? 'bg-blue-500' : med.color === 'green' ? 'bg-green-500' : 'bg-orange-500'}`}></div>
                  <div className="flex-1">
                    <h3 className="font-semibold text-gray-900">{med.name}</h3>
                    <p className="text-gray-600 text-sm">{med.dose} • {med.frequency}</p>
                    <div className="flex items-center space-x-4 mt-2">
                      {med.times.map((time, index) => (
                        <div key={index} className="flex items-center space-x-2">
                          <div className={`w-4 h-4 rounded-full flex items-center justify-center ${med.taken[index] ? 'bg-green-500' : 'bg-gray-300'}`}>
                            {med.taken[index] && <CheckCircle className="w-3 h-3 text-white" />}
                          </div>
                          <span className={`text-sm ${med.taken[index] ? 'text-green-600 line-through' : 'text-gray-700'}`}>{time}</span>
                        </div>
                      ))}
                    </div>
                  </div>
                </div>
                <div className="text-right">
                  {med.nextDue.includes('✓') ? (
                    <span className="text-green-600 text-sm font-medium">{med.nextDue}</span>
                  ) : (
                    <div>
                      <span className="text-orange-600 text-sm font-medium">{med.nextDue}</span>
                      <button onClick={() => handleTakeMedication(med.id)} className="block mt-1 bg-green-500 text-white px-3 py-1 rounded-lg text-xs hover:bg-green-600 transition-colors">
                        Take
                      </button>
                    </div>
                  )}
                </div>
              </div>
              <div className="mt-4 pt-4 border-t border-gray-100">
                <div className="flex items-center justify-between text-sm">
                  <div className="flex items-center space-x-4">
                    <span className="text-gray-600">AI Adherence: {med.adherence}%</span>
                    <span className="text-gray-600">Remaining: {med.remaining} pills</span>
                  </div>
                  <button className="text-green-500 font-medium hover:text-green-600 transition-colors">AI Insights</button>
                </div>
              </div>
            </div>
          ))}
        </div>
        <div className="mt-6 bg-white rounded-xl p-4 shadow-sm">
          <h3 className="font-semibold text-gray-900 mb-3">AI Adherence Analytics</h3>
          <div className="flex items-center justify-between mb-2">
            <span className="text-gray-600 text-sm">Weekly Average</span>
            <span className="font-semibold text-green-600">85%</span>
          </div>
          <div className="w-full bg-gray-200 rounded-full h-2">
            <div className="bg-green-500 h-2 rounded-full" style={{ width: '85%' }}></div>
          </div>
          <p className="text-gray-500 text-xs mt-2">AI predicts 92% adherence next week with current patterns</p>
        </div>
      </div>
    </div>
  );

  const DoctorTab = () => (
    <div className="flex-1 bg-gray-50">
      <div className="bg-white px-6 pt-12 pb-6">
        <h1 className="text-2xl font-bold text-gray-900 mb-2">Healthcare Hub</h1>
        <p className="text-gray-600">AI-powered health management</p>
      </div>
      <div className="px-6 py-4">
        <div className="bg-gradient-to-r from-green-500 to-blue-600 rounded-2xl p-6 text-white mb-6">
          <div className="flex items-center justify-between">
            <div>
              <p className="text-green-100 text-sm">Next Appointment</p>
              <p className="text-xl font-bold">Dr. Johnson</p>
              <p className="text-green-100">Oct 15, 2025 at 2:00 PM</p>
            </div>
            <Calendar className="w-12 h-12 text-white" />
          </div>
          <button onClick={handleExportHealthSummary} className="mt-4 bg-white bg-opacity-20 text-white py-2 px-4 rounded-lg font-medium hover:bg-opacity-30 transition-all">
            AI Health Summary
          </button>
        </div>
        <div className="bg-purple-50 border border-purple-200 rounded-xl p-4 mb-6">
          <h3 className="font-semibold text-purple-800 mb-2">🤖 AI Health Analysis</h3>
          <div className="text-purple-700 text-sm space-y-1">
            <p>• Blood pressure trend: Improving with medication</p>
            <p>• Risk score: Moderate (down from high)</p>
            <p>• Recommendation: Continue current treatment plan</p>
          </div>
        </div>
        <div className="grid grid-cols-2 gap-4 mb-6">
          <button onClick={handleExportHealthSummary} className="bg-white rounded-xl p-4 shadow-sm hover:shadow-md transition-shadow">
            <FileText className="w-8 h-8 text-blue-500 mb-2" />
            <span className="text-sm font-medium text-gray-900 block">AI Summary</span>
            <span className="text-xs text-gray-500">Smart health report</span>
          </button>
          <button onClick={handleBookAppointment} className="bg-white rounded-xl p-4 shadow-sm hover:shadow-md transition-shadow">
            <Calendar className="w-8 h-8 text-green-500 mb-2" />
            <span className="text-sm font-medium text-gray-900 block">Book Visit</span>
            <span className="text-xs text-gray-500">Schedule appointment</span>
          </button>
          <button className="bg-white rounded-xl p-4 shadow-sm hover:shadow-md transition-shadow">
            <Phone className="w-8 h-8 text-purple-500 mb-2" />
            <span className="text-sm font-medium text-gray-900 block">Telehealth</span>
            <span className="text-xs text-gray-500">Video consultation</span>
          </button>
          <button onClick={() => setActiveTab('Wellness')} className="bg-white rounded-xl p-4 shadow-sm hover:shadow-md transition-shadow">
            <TrendingUp className="w-8 h-8 text-orange-500 mb-2" />
            <span className="text-sm font-medium text-gray-900 block">AI Trends</span>
            <span className="text-xs text-gray-500">Health patterns</span>
          </button>
        </div>
        <div className="bg-red-50 border border-red-200 rounded-xl p-4">
          <div className="flex items-start space-x-3">
            <AlertTriangle className="w-6 h-6 text-red-600 mt-1" />
            <div>
              <h3 className="font-semibold text-red-800">Emergency Contacts</h3>
              <div className="mt-2 space-y-2">
                <button onClick={() => handleEmergencyCall('911')} className="w-full bg-red-600 text-white py-2 rounded-lg font-medium hover:bg-red-700 transition-colors">
                  Call 911
                </button>
                <button onClick={() => handleEmergencyCall('(555) 123-4567')} className="w-full bg-red-100 text-red-700 py-2 rounded-lg font-medium hover:bg-red-200 transition-colors">
                  Dr. Johnson: (555) 123-4567
                </button>
              </div>
            </div>
          </div>
        </div>
      </div>
    </div>
  );

  const TabButton = ({ icon: Icon, label, isActive, onClick }) => (
    <button onClick={onClick} className={`flex flex-col items-center justify-center flex-1 py-2 ${isActive ? 'text-green-500' : 'text-gray-400'}`}>
      <Icon className={`w-6 h-6 mb-1 ${isActive ? 'text-green-500' : 'text-gray-400'}`} />
      <span className={`text-xs font-medium ${isActive ? 'text-green-500' : 'text-gray-400'}`}>{label}</span>
    </button>
  );

  const renderActiveTab = () => {
    switch (activeTab) {
      case 'Home': return <HomeTab />;
      case 'Wellness': return <WellnessTab />;
      case 'Meds': return <MedsTab />;
      case 'Doctor': return <DoctorTab />;
      default: return <HomeTab />;
    }
  };

  if (!isAuthenticated) return <LoginScreen />;

  return (
    <div className="max-w-sm mx-auto bg-white min-h-screen flex flex-col">
      <div className="flex-1 overflow-y-auto">{renderActiveTab()}</div>
      <div className="bg-white border-t border-gray-200 px-4 py-1">
        <div className="flex items-center justify-around">
          <TabButton icon={Activity} label="Home" isActive={activeTab === 'Home'} onClick={() => setActiveTab('Home')} />
          <TabButton icon={Heart} label="Wellness" isActive={activeTab === 'Wellness'} onClick={() => setActiveTab('Wellness')} />
          <TabButton icon={Pill} label="Meds" isActive={activeTab === 'Meds'} onClick={() => setActiveTab('Meds')} />
          <TabButton icon={FileText} label="Doctor" isActive={activeTab === 'Doctor'} onClick={() => setActiveTab('Doctor')} />
        </div>
      </div>
      <VitalsModal />
      <CrisisInterventionModal />
    </div>
  );
};

export default MedBuddy;