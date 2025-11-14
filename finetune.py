# health_bot.py - Complete Health Assistant Bot
import pandas as pd
import numpy as np
import joblib
import re
import os
from datetime import datetime, timedelta
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split, GridSearchCV, cross_val_score
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import warnings
warnings.filterwarnings("ignore")

class DiseasePredictor:
    def __init__(self):
        self.model = None
        self.symptom_columns = []
        self.disease_mapping = {}
        self.is_trained = False
        self.symptom_importance = {}
        
    def load_data(self, data_path, labels_path):
        """Load and prepare training data with validation"""
        try:
            # Load main dataset
            self.df = pd.read_csv(data_path)
            print(f"✅ Loaded dataset with {len(self.df)} records")
            
            # Check for class imbalance
            disease_counts = self.df['disease'].value_counts()
            print(f"📊 Disease distribution:")
            for disease, count in disease_counts.head(10).items():
                print(f"   {disease}: {count} samples")
            
            if len(disease_counts) < 5:
                print("⚠️  Very few disease classes detected")
            
            # Load disease labels
            labels_df = pd.read_csv(labels_path)
            self.disease_mapping = dict(zip(labels_df['disease_labels'], labels_df['disease']))
            print(f"✅ Loaded {len(self.disease_mapping)} disease mappings")
            
            # Prepare features and target
            self.symptom_columns = [col for col in self.df.columns if col not in ['disease', 'disease_labels']]
            self.X = self.df[self.symptom_columns]
            self.y = self.df['disease_labels']
            
            print(f"🔍 Found {len(self.symptom_columns)} symptoms")
            print(f"💊 Sample symptoms: {self.symptom_columns[:5]}")
            
            # Analyze symptom frequency
            symptom_freq = self.X.sum().sort_values(ascending=False)
            print(f"📈 Most common symptoms: {symptom_freq.head(5).to_dict()}")
            
            return True
            
        except Exception as e:
            print(f"❌ Error loading data: {e}")
            return False
    
    def train_simple_model(self):
        """Train a simple model without fine-tuning (faster)"""
        if not hasattr(self, 'X'):
            print("❌ Data not loaded. Call load_data() first.")
            return False
            
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            self.X, self.y, test_size=0.2, random_state=42, stratify=self.y
        )
        
        print(f"📊 Training on {X_train.shape[0]} samples")
        print(f"📊 Testing on {X_test.shape[0]} samples")
        
        # Train optimized model
        self.model = RandomForestClassifier(
            n_estimators=200,
            max_depth=20,
            min_samples_split=5,
            min_samples_leaf=2,
            class_weight='balanced',
            random_state=42,
            n_jobs=-1
        )
        
        self.model.fit(X_train, y_train)
        self.is_trained = True
        
        # Evaluate
        train_score = self.model.score(X_train, y_train)
        test_score = self.model.score(X_test, y_test)
        
        print(f"✅ Model trained successfully!")
        print(f"📈 Training accuracy: {train_score:.3f}")
        print(f"📈 Testing accuracy: {test_score:.3f}")
        
        # Feature importance
        self._analyze_feature_importance()
        
        return True

    def _analyze_feature_importance(self):
        """Analyze which symptoms are most important for predictions"""
        if self.model is None:
            return
        
        importance_df = pd.DataFrame({
            'symptom': self.symptom_columns,
            'importance': self.model.feature_importances_
        }).sort_values('importance', ascending=False)
        
        self.symptom_importance = importance_df.set_index('symptom')['importance'].to_dict()
        
        print("\n🔍 Top 10 Most Important Symptoms:")
        for i, row in importance_df.head(10).iterrows():
            print(f"   {row['symptom']}: {row['importance']:.4f}")
    
    def enhanced_preprocess_symptoms(self, user_input):
        """Enhanced preprocessing with better symptom mapping"""
        if not user_input or not isinstance(user_input, str):
            return {}, []
            
        # Convert to lowercase and clean
        text = user_input.lower().strip()
        
        # Remove punctuation and extra spaces
        text = re.sub(r'[^\w\s]', ' ', text)
        text = re.sub(r'\s+', ' ', text)
        
        # Initialize binary vector
        symptom_vector = {symptom: 0 for symptom in self.symptom_columns}
        extracted_symptoms = []
        
        # Enhanced symptom variations mapping
        symptom_variations = self._create_enhanced_symptom_mapping()
        
        # First pass: exact matches and variations
        for symptom in self.symptom_columns:
            symptom_clean = symptom.lower().replace('_', ' ')
            
            # Check for exact matches
            if symptom_clean in text:
                symptom_vector[symptom] = 1
                extracted_symptoms.append(symptom)
                continue
                
            # Check for variations
            if symptom in symptom_variations:
                for variation in symptom_variations[symptom]:
                    if variation in text:
                        symptom_vector[symptom] = 1
                        extracted_symptoms.append(symptom)
                        break
        
        # Second pass: check for multi-word symptoms
        for symptom in self.symptom_columns:
            if symptom_vector[symptom] == 1:  # Already detected
                continue
                
            symptom_words = symptom.lower().replace('_', ' ').split()
            if len(symptom_words) > 1:
                # Check if all words appear in the text
                if all(word in text for word in symptom_words):
                    symptom_vector[symptom] = 1
                    extracted_symptoms.append(symptom)
        
        return symptom_vector, extracted_symptoms
    
    def _create_enhanced_symptom_mapping(self):
        """Create comprehensive symptom variations mapping"""
        return {
            'itching': ['itching', 'itchy', 'itch'],
            'skin_rash': ['skin rash', 'rashes', 'skin irritation'],
            'nodal_skin_eruptions': ['skin eruptions', 'nodal eruptions'],
            'continuous_sneezing': ['sneezing', 'continuous sneezing'],
            'shivering': ['shivering', 'shivers'],
            'chills': ['chills', 'cold chills'],
            'joint_pain': ['joint pain', 'joint ache'],
            'stomach_pain': ['stomach pain', 'abdominal pain', 'belly ache'],
            'acidity': ['acidity', 'acid reflux', 'heartburn'],
            'ulcers_on_tongue': ['tongue ulcers', 'mouth ulcers'],
            'vomiting': ['vomiting', 'vomit', 'throwing up'],
            'burning_micturition': ['burning urination', 'painful urination'],
            'fatigue': ['fatigue', 'tiredness', 'exhaustion'],
            'weight_gain': ['weight gain', 'gaining weight'],
            'anxiety': ['anxiety', 'nervousness'],
            'cold_hands_and_feets': ['cold hands', 'cold feet'],
            'mood_swings': ['mood swings', 'mood changes'],
            'weight_loss': ['weight loss', 'losing weight'],
            'restlessness': ['restlessness', 'agitation'],
            'lethargy': ['lethargy', 'sluggishness'],
            'cough': ['cough', 'coughing'],
            'high_fever': ['high fever', 'fever', 'temperature'],
            'breathlessness': ['breathlessness', 'shortness of breath'],
            'sweating': ['sweating', 'sweats'],
            'dehydration': ['dehydration', 'dehydrated'],
            'indigestion': ['indigestion', 'upset stomach'],
            'headache': ['headache', 'head pain', 'migraine'],
            'yellowish_skin': ['yellowish skin', 'jaundice'],
            'nausea': ['nausea', 'sick to stomach', 'queasy'],
            'loss_of_appetite': ['loss of appetite', 'no appetite'],
            'back_pain': ['back pain', 'backache'],
            'constipation': ['constipation', 'difficulty passing stool'],
            'abdominal_pain': ['abdominal pain', 'stomach ache'],
            'diarrhoea': ['diarrhoea', 'diarrhea', 'loose motions'],
            'mild_fever': ['mild fever', 'low grade fever'],
            'chest_pain': ['chest pain', 'chest discomfort'],
            'weakness_in_limbs': ['weak limbs', 'limb weakness'],
            'fast_heart_rate': ['fast heart rate', 'tachycardia'],
            'neck_pain': ['neck pain', 'neckache'],
            'dizziness': ['dizziness', 'dizzy', 'lightheaded'],
            'cramps': ['cramps', 'muscle cramps'],
            'bruising': ['bruising', 'bruises'],
            'obesity': ['obesity', 'overweight'],
            'swollen_legs': ['swollen legs', 'leg edema'],
            'swollen_blood_vessels': ['swollen blood vessels', 'varicose veins'],
            'excessive_hunger': ['excessive hunger', 'always hungry'],
            'muscle_pain': ['muscle pain', 'body aches'],
            'red_spots_over_body': ['red spots', 'body spots'],
            'belly_pain': ['belly pain', 'abdominal pain'],
            'watering_from_eyes': ['watery eyes', 'tearing'],
            'increased_appetite': ['increased appetite', 'more hungry'],
            'polyuria': ['polyuria', 'frequent urination'],
            'family_history': ['family history', 'genetic'],
            'lack_of_concentration': ['lack of concentration', 'poor focus'],
            'visual_disturbances': ['visual disturbances', 'vision problems'],
            'receiving_blood_transfusion': ['blood transfusion', 'received blood'],
            'stomach_bleeding': ['stomach bleeding', 'gastric bleed'],
            'distention_of_abdomen': ['abdominal distention', 'bloated abdomen'],
            'history_of_alcohol_consumption': ['alcohol history', 'drinking history'],
            'blood_in_sputum': ['blood in sputum', 'coughing blood'],
            'palpitations': ['palpitations', 'heart palpitations'],
            'painful_walking': ['painful walking', 'walking pain'],
            'pus_filled_pimples': ['pus pimples', 'pustules'],
            'blackheads': ['blackheads', 'comedones'],
            'scurring': ['scurring', 'scabs'],
            'skin_peeling': ['skin peeling', 'peeling skin'],
            'blister': ['blister', 'blisters'],
            'red_sore_around_nose': ['red sore nose', 'nasal sore'],
            'yellow_crust_ooze': ['yellow crust', 'oozing']
        }
    
    def predict_disease(self, user_input):
        """Predict disease from user input with confidence threshold"""
        if not self.is_trained:
            return {
                'success': False,
                'error': "Model not trained. Please train the model first."
            }
        
        try:
            # Preprocess user input
            symptom_vector, extracted_symptoms = self.enhanced_preprocess_symptoms(user_input)
            
            if not extracted_symptoms:
                return {
                    'success': False,
                    'error': "No recognizable symptoms found. Please describe your symptoms clearly.",
                    'suggestion': "Try: 'fever', 'cough', 'headache', 'chest pain', 'skin rash', etc."
                }
            
            print(f"🎯 Extracted symptoms: {extracted_symptoms}")
            
            # Convert to DataFrame for prediction
            input_df = pd.DataFrame([symptom_vector])[self.symptom_columns]
            
            # Make prediction
            disease_code = self.model.predict(input_df)[0]
            confidence_scores = self.model.predict_proba(input_df)[0]
            confidence = np.max(confidence_scores)
            
            disease_name = self.disease_mapping.get(disease_code, "Unknown Condition")
            
            # Apply confidence threshold
            if confidence < 0.3:  # Low confidence threshold
                disease_name = "General Health Condition"
                confidence = 0.5
            
            return {
                'success': True,
                'raw_symptoms': user_input,
                'extracted_symptoms': extracted_symptoms,
                'prediction': {
                    'disease': disease_name,
                    'disease_code': disease_code,
                    'confidence': confidence
                },
                'symptom_vector': symptom_vector
            }
            
        except Exception as e:
            return {
                'success': False,
                'error': f"Prediction error: {str(e)}"
            }
    
    def save_model(self, model_path='models/disease_predictor.joblib'):
        """Save the trained model"""
        if not self.is_trained:
            print("❌ Model not trained. Cannot save.")
            return False
            
        os.makedirs(os.path.dirname(model_path), exist_ok=True)
        
        # Save model and metadata
        model_data = {
            'model': self.model,
            'symptom_columns': self.symptom_columns,
            'disease_mapping': self.disease_mapping,
            'is_trained': self.is_trained
        }
        
        joblib.dump(model_data, model_path)
        print(f"💾 Model saved to {model_path}")
        return True
    
    def load_model(self, model_path='models/disease_predictor.joblib'):
        """Load a trained model"""
        try:
            model_data = joblib.load(model_path)
            self.model = model_data['model']
            self.symptom_columns = model_data['symptom_columns']
            self.disease_mapping = model_data['disease_mapping']
            self.is_trained = model_data['is_trained']
            
            print(f"✅ Model loaded from {model_path}")
            print(f"🔍 {len(self.symptom_columns)} symptoms available")
            print(f"💊 {len(self.disease_mapping)} diseases known")
            
            return True
        except Exception as e:
            print(f"❌ Error loading model: {e}")
            return False

class HealthBot:
    def __init__(self):
        self.predictor = DiseasePredictor()
        self.patient_records = []
        self.patient_counter = 1
        self.appointments = []
        
        # Available doctors by specialization
        self.available_doctors = {
            'General Physician': ['Dr. Sharma', 'Dr. Patel', 'Dr. Kumar'],
            'Cardiologist': ['Dr. Singh', 'Dr. Reddy'],
            'Dermatologist': ['Dr. Gupta', 'Dr. Joshi'],
            'Neurologist': ['Dr. Mishra', 'Dr. Desai'],
            'Pediatrician': ['Dr. Iyer', 'Dr. Nair'],
            'Gastroenterologist': ['Dr. Mehta', 'Dr. Choudhary'],
            'Pulmonologist': ['Dr. Verma', 'Dr. Aggarwal']
        }
        
    def initialize_system(self):
        """Initialize the prediction system"""
        print("🚀 Initializing Jeevan Vani Health System...")
        
        # Try to load existing model first
        if self.predictor.load_model():
            print("✅ System ready with pre-trained model!")
            return True
        else:
            # Train new model
            print("🔄 Training new model...")
            if self.predictor.load_data('final_data.csv', 'labels.csv'):
                if self.predictor.train_simple_model():
                    self.predictor.save_model()
                    print("✅ System ready with newly trained model!")
                    return True
        
        print("❌ Failed to initialize system.")
        return False
    
    def get_doctor_specialization(self, disease_name):
        """Get appropriate doctor specialization based on disease"""
        disease_lower = disease_name.lower()
        
        if any(word in disease_lower for word in ['heart', 'cardio', 'chest', 'blood pressure', 'hypertension']):
            return 'Cardiologist'
        elif any(word in disease_lower for word in ['skin', 'rash', 'itching', 'acne', 'dermatitis', 'allergy']):
            return 'Dermatologist'
        elif any(word in disease_lower for word in ['brain', 'neuro', 'paralysis', 'migraine', 'headache', 'stroke']):
            return 'Neurologist'
        elif any(word in disease_lower for word in ['child', 'pediatric', 'baby', 'infant']):
            return 'Pediatrician'
        elif any(word in disease_lower for word in ['stomach', 'gastric', 'diarrhea', 'vomiting', 'indigestion']):
            return 'Gastroenterologist'
        elif any(word in disease_lower for word in ['lung', 'breath', 'asthma', 'cough', 'cold', 'pneumonia']):
            return 'Pulmonologist'
        else:
            return 'General Physician'
    
    def create_patient_record(self, name, age, raw_symptoms, prediction_result):
        """Create and store patient record"""
        record = {
            'patient_id': f"PAT{self.patient_counter:04d}",
            'timestamp': datetime.now(),
            'name': name,
            'age': age,
            'raw_symptoms': raw_symptoms,
            'extracted_symptoms': prediction_result['extracted_symptoms'],
            'predicted_disease': prediction_result['prediction']['disease'],
            'confidence': prediction_result['prediction']['confidence'],
            'doctor_specialization': self.get_doctor_specialization(prediction_result['prediction']['disease']),
            'status': 'consultation_pending'
        }
        
        self.patient_records.append(record)
        self.patient_counter += 1
        
        return record['patient_id']
    
    def book_appointment(self, patient_id, doctor_name):
        """Book an appointment for patient"""
        appointment_time = datetime.now() + timedelta(minutes=30)
        
        appointment = {
            'appointment_id': f"APT{len(self.appointments) + 1:04d}",
            'patient_id': patient_id,
            'doctor_name': doctor_name,
            'scheduled_time': appointment_time,
            'status': 'confirmed'
        }
        
        self.appointments.append(appointment)
        
        # Update patient record
        for record in self.patient_records:
            if record['patient_id'] == patient_id:
                record['status'] = 'appointment_booked'
                record['assigned_doctor'] = doctor_name
                record['appointment_time'] = appointment_time
                break
        
        return appointment
    
    def save_patient_data(self):
        """Save all patient records to CSV"""
        if self.patient_records:
            os.makedirs('data', exist_ok=True)
            df = pd.DataFrame(self.patient_records)
            df.to_csv('data/patient_records.csv', index=False)
            print(f"💾 Saved {len(self.patient_records)} patient records to data/patient_records.csv")

class InteractiveBot:
    def __init__(self, health_bot):
        self.health_bot = health_bot
        self.current_patient = None
    
    def start_conversation(self):
        """Start the interactive conversation"""
        print("\n" + "="*60)
        print("🩺 WELCOME TO JEEVAN VANI HEALTH ASSISTANT")
        print("="*60)
        print("I'm here to help you with your health concerns.")
        print("I'll analyze your symptoms and connect you with a doctor if needed.")
        print("Type 'quit' at any time to end the conversation.\n")
        
        self.collect_patient_info()
    
    def collect_patient_info(self):
        """Collect basic patient information"""
        print("📝 Let's start with your basic information:")
        print("-" * 40)
        
        # Get name
        while True:
            name = input("What is your name? ").strip()
            if self.check_quit(name):
                return
            if name:
                break
            print("❌ Please enter your name.")
        
        # Get age
        while True:
            age = input("How old are you? ").strip()
            if self.check_quit(age):
                return
            if age.isdigit() and 1 <= int(age) <= 120:
                break
            print("❌ Please enter a valid age (1-120).")
        
        self.current_patient = {
            'name': name,
            'age': int(age)
        }
        
        print(f"\n👋 Thank you, {name}! Now let's talk about your symptoms.")
        self.collect_symptoms()
    
    def collect_symptoms(self):
        """Collect and analyze symptoms"""
        print("\n💬 Please describe your symptoms in detail.")
        print("Examples:")
        print("  • 'I have fever and cough since morning'")
        print("  • 'Headache with vomiting'") 
        print("  • 'Chest pain and breathing difficulty'")
        print("  • 'Skin rash and itching on arms'")
        print("-" * 50)
        
        while True:
            raw_symptoms = input("\nHow are you feeling? What symptoms are you experiencing?\n> ").strip()
            
            if self.check_quit(raw_symptoms):
                return
            
            if len(raw_symptoms) < 5:
                print("❌ Please describe your symptoms in more detail.")
                continue
            
            print("\n🔍 Analyzing your symptoms...")
            prediction_result = self.health_bot.predictor.predict_disease(raw_symptoms)
            
            if prediction_result['success']:
                self.handle_prediction(raw_symptoms, prediction_result)
                break
            else:
                print(f"❌ {prediction_result['error']}")
                if 'suggestion' in prediction_result:
                    print(f"💡 {prediction_result['suggestion']}")
    
    def handle_prediction(self, raw_symptoms, prediction_result):
        """Handle the prediction result and offer appointment"""
        prediction = prediction_result['prediction']
        extracted_symptoms = prediction_result['extracted_symptoms']
        
        # Create patient record
        patient_id = self.health_bot.create_patient_record(
            self.current_patient['name'],
            self.current_patient['age'],
            raw_symptoms,
            prediction_result
        )
        
        self.current_patient['id'] = patient_id
        
        # Display results
        print("\n" + "="*50)
        print("📋 HEALTH ASSESSMENT RESULTS")
        print("="*50)
        
        print(f"👤 Patient: {self.current_patient['name']}")
        print(f"🎯 Extracted symptoms: {', '.join(extracted_symptoms)}")
        print(f"💡 Preliminary assessment: {prediction['disease']}")
        print(f"📊 Confidence level: {prediction['confidence']:.1%}")
        
        # Generate the conversational message
        print(f"\n Hello {self.current_patient['name']}!")
        print(f"   Based on your symptoms: {', '.join(extracted_symptoms)}")
        print(f"   You might be having {prediction['disease'].lower()}.")
        print(f"   Please stay calm and take proper rest.")
        print(f"   Avoid self-medication and stay hydrated.")
        
        # Determine doctor specialization
        specialization = self.health_bot.get_doctor_specialization(prediction['disease'])
        available_doctors = self.health_bot.available_doctors.get(specialization, ['Dr. Sharma'])
        
        print(f"\n👨‍⚕️ I recommend consulting a {specialization}")
        print(f"   Available: {available_doctors[0]}")
        
        self.offer_appointment(available_doctors[0], specialization)
    
    def offer_appointment(self, doctor_name, specialization):
        """Offer to book an appointment"""
        print(f"\n📅 Shall I book an appointment with {doctor_name} ({specialization})?")
        
        while True:
            response = input("Please respond with 'yes' or 'no': ").strip().lower()
            
            if self.check_quit(response):
                return
            
            if response in ['yes', 'y', 'yeah', 'yep', 'ok', 'okay', 'sure']:
                self.book_appointment(doctor_name)
                break
            elif response in ['no', 'n', 'nah', 'not now', 'later']:
                print(f"\n👍 Okay, {self.current_patient['name']}! No problem.")
                print("💊 Please monitor your symptoms and consult a doctor if they worsen.")
                print("🌟 Take care and get well soon!")
                break
            else:
                print("❌ Please answer with 'yes' or 'no'.")
    
    def book_appointment(self, doctor_name):
        """Book the appointment"""
        print("\n📅 Booking your appointment now...")
        
        appointment = self.health_bot.book_appointment(self.current_patient['id'], doctor_name)
        scheduled_time = appointment['scheduled_time'].strftime("%I:%M %p")
        
        print("\n✅ APPOINTMENT BOOKED SUCCESSFULLY!")
        print("=" * 40)
        print(f"👤 Patient: {self.current_patient['name']}")
        print(f"🩺 Doctor: {doctor_name}")
        print(f"⏰ Time: Within 30 minutes ({scheduled_time})")
        print(f"🎫 Appointment ID: {appointment['appointment_id']}")
        print(f"📋 Patient ID: {self.current_patient['id']}")
        
        print(f"\n💬 Important instructions:")
        print(f"   • Please be available for the next 30 minutes")
        print(f"   • The doctor will call you for consultation")
        print(f"   • Stay in a quiet place for the call")
        print(f"   • Keep your medical history ready if available")
        
        print(f"\n🩺 Thank you for using Jeevan Vani! Get well soon! 🌟")
    
    def check_quit(self, text):
        """Check if user wants to quit"""
        if text.lower() in ['quit', 'exit', 'bye', 'goodbye', 'stop']:
            print("\n👋 Thank you for using Jeevan Vani. Take care and get well soon!")
            return True
        return False

def main():
    """Main function to run the health bot"""
    # Initialize health bot
    health_bot = HealthBot()
    
    # Initialize system (load or train model)
    if not health_bot.initialize_system():
        print("❌ Failed to initialize the health system. Please check your data files.")
        return
    
    # Start interactive bot
    chatbot = InteractiveBot(health_bot)
    chatbot.start_conversation()
    
    # Save all patient data
    health_bot.save_patient_data()
    
    print(f"\n📊 Session Summary:")
    print(f"   Patients processed: {len(health_bot.patient_records)}")
    print(f"   Appointments booked: {len(health_bot.appointments)}")

if __name__ == "__main__":
    main()