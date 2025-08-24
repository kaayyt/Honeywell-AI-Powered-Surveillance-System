#!/usr/bin/env python3
"""
Demo script to generate sample suspicious activity alerts
"""
import json
import os
from datetime import datetime, timedelta
import random

def create_demo_alerts():
    """Create sample alerts for demonstration"""
    
    # Ensure output directory exists
    os.makedirs('output/alerts', exist_ok=True)
    
    # Sample alert types and descriptions
    alert_types = [
        ('loitering', 'Person loitering near entrance for 45 seconds', 0.85),
        ('loitering', 'Individual staying in restricted area for 2 minutes', 0.92),
        ('abandoned_object', 'Suspicious package left unattended', 0.78),
        ('abandoned_object', 'Backpack abandoned in lobby', 0.81),
        ('weird_movement', 'Unusual motion pattern detected in parking lot', 0.76),
        ('weird_movement', 'Erratic movement near security checkpoint', 0.83),
        ('high_activity', 'Unusual crowd gathering in restricted zone', 0.79),
        ('high_activity', 'Multiple people entering unauthorized area', 0.74),
        ('suspicious_activity', 'Person attempting to access restricted door', 0.88),
        ('suspicious_activity', 'Vehicle circling building multiple times', 0.82)
    ]
    
    # Generate alerts over the last 24 hours
    alerts = []
    base_time = datetime.now() - timedelta(hours=24)
    
    for i, (alert_type, description, confidence) in enumerate(alert_types):
        # Randomize timestamp within last 24 hours
        random_hours = random.uniform(0, 24)
        timestamp = base_time + timedelta(hours=random_hours)
        
        # Determine severity and category
        if alert_type in ['loitering', 'abandoned_object']:
            severity = 'high'
        elif alert_type == 'suspicious_activity':
            severity = 'high'
        else:
            severity = 'medium'
        
        # Categorize alerts
        categories = {
            'loitering': 'Behavioral',
            'weird_movement': 'Behavioral',
            'abandoned_object': 'Object',
            'high_activity': 'Activity',
            'suspicious_activity': 'Security'
        }
        category = categories.get(alert_type, 'General')
        
        # Generate random duration for relevant alerts
        duration = None
        if alert_type in ['loitering', 'abandoned_object']:
            duration = random.uniform(30, 180)  # 30 seconds to 3 minutes
        
        alert = {
            'id': i,
            'type': alert_type,
            'description': description,
            'confidence': confidence,
            'timestamp': timestamp.isoformat(),
            'video_path': f'output/demo_video_{i:02d}.mp4',
            'frame_path': f'output/screenshots/suspicious_{i:02d}.jpg',
            'bbox': [random.randint(100, 500), random.randint(100, 400), 
                    random.randint(600, 800), random.randint(500, 700)],
            'class_name': 'person' if alert_type in ['loitering', 'suspicious_activity'] else 'object',
            'duration': duration,
            'location': random.choice(['Main Entrance', 'Parking Lot', 'Lobby', 'Security Checkpoint', 'Restricted Area']),
            'severity': severity,
            'status': 'active',
            'acknowledged': random.choice([True, False]),
            'category': category
        }
        
        alerts.append(alert)
    
    # Sort by timestamp (newest first)
    alerts.sort(key=lambda x: x['timestamp'], reverse=True)
    
    # Save to file
    alerts_file = 'output/alerts/alerts.json'
    with open(alerts_file, 'w') as f:
        json.dump(alerts, f, indent=2)
    
    print(f"✅ Created {len(alerts)} demo alerts")
    print(f"📁 Saved to: {alerts_file}")
    
    # Print summary
    print("\n📊 Alert Summary:")
    categories = {}
    severities = {}
    types = {}
    
    for alert in alerts:
        # Count by category
        cat = alert['category']
        categories[cat] = categories.get(cat, 0) + 1
        
        # Count by severity
        sev = alert['severity']
        severities[sev] = severities.get(sev, 0) + 1
        
        # Count by type
        typ = alert['type']
        types[typ] = types.get(typ, 0) + 1
    
    print(f"   Categories: {categories}")
    print(f"   Severities: {severities}")
    print(f"   Types: {types}")
    
    print("\n🎯 Now refresh your dashboard to see these alerts!")
    print("   Visit: http://172.25.210.85:5000/")

if __name__ == "__main__":
    create_demo_alerts() 