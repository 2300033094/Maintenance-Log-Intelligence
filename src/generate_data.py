# src/generate_data.py - COMPLETE REALISTIC DATASET
import pandas as pd
import numpy as np
import random
from datetime import datetime, timedelta
import faker

fake = faker.Faker()

def generate_realistic_dataset(n_samples=5000):
    """Generate OEM-quality multilingual maintenance logs"""
    
    # REAL fault categories (10 classes - imbalanced like real data)
    fault_dist = [0.20, 0.18, 0.12, 0.10, 0.08, 0.07, 0.10, 0.05, 0.06, 0.04]
    fault_categories = [
        'ENGINE_FAILURE', 'ELECTRICAL_FAULT', 'BRAKE_ISSUE', 'TRANSMISSION_PROBLEM',
        'SUSPENSION_WEAR', 'AC_MALFUNCTION', 'ECU_ERROR', 'FUEL_SYSTEM_LEAK', 
        'STEERING_FAULT', 'EXHAUST_ISSUE'
    ]
    
    # 50+ Realistic parts with acronyms
    parts = [
        'engine', 'ECU', 'brake pads', 'transmission', 'shock absorbers', 
        'AC compressor', 'battery', 'alternator', 'injectors', 'turbocharger',
        'camshaft', 'piston rings', 'O2 sensor', 'DTC P0300', 'glow plugs',
        'ABS module', 'power steering pump', 'radiator', 'thermostat', 'timing belt'
    ]
    
    # Technician phrases (informal + multilingual)
    symptoms = [
        'no start', 'rough idle', 'vibration', 'knocking noise', 'check engine light',
        'overheating', 'white smoke', 'loss of power', 'hard braking', 'pulls to left',
        'समस्या स्टार्टिंग में', 'என்ஜின் சத்தம்', 'ఇంజన్ వైబ్రేషన్'
    ]
    
    actions = [
        'replaced', 'repaired', 'inspected', 'cleaned', 'reset ECU', 'flushed coolant',
        'topped up', 'adjusted valves', 'calibrated sensors', 'road tested'
    ]
    
    acronyms = {
        'ECU': 'Electronic Control Unit', 'DTC': 'Diagnostic Trouble Code',
        'MISFIRE': 'Cylinder Misfire', 'P0130': 'O2 Sensor Malfunction'
    }
    
    logs = []
    vehicles = set()
    
    for i in range(n_samples):
        category = np.random.choice(fault_categories, p=fault_dist)
        part = random.choice(parts)
        symptom = random.choice(symptoms)
        action = random.choice(actions)
        vehicle_id = f"VEH_{random.randint(1000, 9999)}_{random.randint(100,999)}"
        vehicles.add(vehicle_id)
        
        # Realistic log patterns (technician style)
        log_patterns = [
            f"Customer c/o {symptom}. Found {part} faulty. DTC logged. {action} {part}. Road test OK.",
            f"{symptom} reported @ {random.randint(50000,200000)}km. {part} replaced under warranty.",
            f"No start. {part} showing error code. {action}. Customer collected vehicle.",
            f"Routine service. Detected {symptom}. {part} inspection - {action}. TBC next service."
        ]
        
        log_text = random.choice(log_patterns)
        
        # Add multilingual + acronyms randomly
        if random.random() < 0.3:
            log_text += f" {random.choice(list(acronyms.keys()))}"
        if random.random() < 0.15:
            log_text += f". {random.choice(['समस्या', 'பிரச்சனை', 'సమస్య'])}"
        
        logs.append({
            'log_id': f'LOG_{i+1:05d}',
            'timestamp': fake.date_time_between(start_date='-2y', end_date='now'),
            'technician': fake.name(),
            'vehicle_id': vehicle_id,
            'mileage': random.randint(15000, 250000),
            'log_text': log_text,
            'fault_category': category,
            'warranty_claim': random.random() < 0.4,
            'repair_cost': round(random.uniform(500, 15000), 2)
        })
    
    df = pd.DataFrame(logs)
    print(f"✅ Generated {len(df)} realistic logs")
    print("\n📊 Fault Distribution:")
    print(df['fault_category'].value_counts())
    print(f"\n🚗 Unique Vehicles: {df['vehicle_id'].nunique()}")
    
    return df

# Generate and save
if __name__ == "__main__":
    dataset = generate_realistic_dataset(5000)
    dataset.to_csv('../data/synthetic_logs.csv', index=False)
    print("💾 Saved to data/synthetic_logs.csv")
