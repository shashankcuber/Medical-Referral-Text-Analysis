import random
from datetime import datetime, timedelta
from typing import Dict, Any
from PIL import Image, ImageDraw, ImageFont
import textwrap
import os

class MedicalReferralImageGenerator:
    def __init__(self):
        self.clinics = [
            "Alberta Health Services - University of Alberta Hospital",
            "Alberta Health Services - Royal Alexandra Hospital",
            "Alberta Health Services - Foothills Medical Centre",
            "Alberta Health Services - Peter Lougheed Centre",
            "Misericordia Community Hospital"
        ]

        self.specialties = {
            "Cardiology": ["chest pain", "arrhythmia", "heart murmur", "hypertension", "dyslipidemia"],
            "Gastroenterology": ["abdominal pain", "GERD", "IBD", "liver function abnormalities", "weight loss"],
            "Orthopedic Surgery": ["joint pain", "fracture", "sports injury", "arthritis", "back pain"],
            "Neurology": ["headaches", "seizures", "memory loss", "tremor", "weakness"],
            "Dermatology": ["suspicious mole", "rash", "acne", "psoriasis", "skin lesion"],
            "Psychiatry": ["depression", "anxiety", "bipolar disorder", "ADHD", "substance abuse"],
            "Endocrinology": ["diabetes", "thyroid disorder", "obesity", "osteoporosis", "hormone imbalance"],
            "Urology": ["kidney stones", "prostate issues", "incontinence", "hematuria", "UTI"],
            "Rheumatology": ["joint pain", "lupus", "rheumatoid arthritis", "fibromyalgia", "gout"],
            "General Surgery": ["gallbladder", "hernia", "appendicitis", "abdominal mass", "breast lump"]
        }

        self.urgency_levels = {
            "URGENT": "within 2 weeks",
            "SEMI-URGENT": "within 4-6 weeks",
            "ROUTINE": "within 3-4 months",
            "ELECTIVE": "as scheduling permits"
        }

        # Image settings
        self.img_width = 2480  # 8.5" at 300 DPI
        self.img_height = 3508  # 11" at 300 DPI
        self.margin = 150
        self.line_height = 45

    def create_medical_document_image(self, title: str, content: str, urgency: str = "ROUTINE") -> Image.Image:
        """Create a professional medical document image"""

        # Create white background
        img = Image.new('RGB', (self.img_width, self.img_height), 'white')
        draw = ImageDraw.Draw(img)

        # Try to use system fonts, fallback to default
        try:
            title_font = ImageFont.truetype("/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf", 48)
            header_font = ImageFont.truetype("/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf", 36)
            body_font = ImageFont.truetype("/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf", 32)
            small_font = ImageFont.truetype("/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf", 28)
        except:
            # Fallback to default font
            try:
                title_font = ImageFont.load_default()
                header_font = ImageFont.load_default()
                body_font = ImageFont.load_default()
                small_font = ImageFont.load_default()
            except:
                # If all else fails, use None
                title_font = header_font = body_font = small_font = None

        y_position = self.margin

        # Draw Alberta Health Services header
        draw.rectangle([self.margin, y_position, self.img_width - self.margin, y_position + 100],
                      fill='#003f7f', outline='#003f7f')
        draw.text((self.margin + 50, y_position + 25), "ALBERTA HEALTH SERVICES",
                 fill='white', font=header_font)
        y_position += 120

        # Draw urgency indicator if urgent
        if urgency == "URGENT":
            draw.rectangle([self.margin, y_position, self.img_width - self.margin, y_position + 60],
                          fill='#ff4444', outline='#ff4444')
            draw.text((self.margin + 50, y_position + 15), "*** URGENT REFERRAL ***",
                     fill='white', font=header_font)
            y_position += 80

        # Draw title
        draw.text((self.margin, y_position), title, fill='black', font=title_font)
        y_position += 80

        # Draw horizontal line
        draw.line([self.margin, y_position, self.img_width - self.margin, y_position],
                 fill='#003f7f', width=3)
        y_position += 40

        # Process and draw content
        lines = content.split('\n')
        for line in lines:
            if not line.strip():
                y_position += self.line_height // 2
                continue

            # Handle different line types
            if line.startswith('RE:') or line.startswith('Dear Dr.') or line.startswith('REFERRAL FOR:'):
                current_font = header_font
                color = '#003f7f'
            elif any(keyword in line.upper() for keyword in ['HISTORY', 'EXAMINATION', 'MEDICATIONS', 'INVESTIGATIONS', 'CLINICAL']):
                current_font = header_font
                color = 'black'
            else:
                current_font = body_font
                color = 'black'

            # Word wrap long lines
            if len(line) > 80:
                wrapped_lines = textwrap.wrap(line, width=80)
                for wrapped_line in wrapped_lines:
                    if y_position > self.img_height - 200:  # Check if near bottom
                        break
                    draw.text((self.margin, y_position), wrapped_line, fill=color, font=current_font)
                    y_position += self.line_height
            else:
                if y_position > self.img_height - 200:  # Check if near bottom
                    break
                draw.text((self.margin, y_position), line, fill=color, font=current_font)
                y_position += self.line_height

        # Draw footer
        footer_y = self.img_height - 150
        draw.line([self.margin, footer_y, self.img_width - self.margin, footer_y],
                 fill='#cccccc', width=2)
        draw.text((self.margin, footer_y + 20),
                 f"Generated: {datetime.now().strftime('%B %d, %Y at %H:%M')} | Alberta Health Services",
                 fill='#666666', font=small_font)

        return img

    def generate_routine_referral_content(self, patient_info: Dict[str, Any]) -> str:
        """Generate routine consultation referral content"""
        content = f"""{patient_info['referring_clinic']}
Dr. {patient_info['referring_doctor']}
{patient_info['referring_address']}
Phone: {patient_info['referring_phone']} | Fax: {patient_info['referring_fax']}

{datetime.now().strftime('%B %d, %Y')}

Dr. {patient_info['consultant_name']}
{patient_info['specialty']} Consultant
{patient_info['consulting_clinic']}

Dear Dr. {patient_info['consultant_name']},

RE: {patient_info['patient_name']} (DOB: {patient_info['dob']})
    AHS#: {patient_info['ahs_number']}

REFERRAL FOR: {patient_info['specialty'].upper()} CONSULTATION - ROUTINE

HISTORY OF PRESENT ILLNESS:
{patient_info['history']}

PAST MEDICAL HISTORY:
{patient_info['pmh']}

CURRENT MEDICATIONS:
{patient_info['medications']}

PHYSICAL EXAMINATION:
Vitals: BP {patient_info['bp']}, HR {patient_info['hr']}, Temp {patient_info['temp']}
{patient_info['physical_exam']}

INVESTIGATIONS COMPLETED:
{patient_info['investigations']}

CLINICAL IMPRESSION:
{patient_info['impression']}

Thank you for your consultation.

Sincerely,
Dr. {patient_info['referring_doctor']}
CPSA#: {patient_info['cpsa_number']}"""
        return content

    def generate_urgent_referral_content(self, patient_info: Dict[str, Any]) -> str:
        """Generate urgent referral content"""
        content = f"""URGENT CONSULTATION REQUIRED

{patient_info['referring_clinic']}
Dr. {patient_info['referring_doctor']}
Phone: {patient_info['referring_phone']}

{datetime.now().strftime('%B %d, %Y')} - {datetime.now().strftime('%H:%M')}

RE: {patient_info['patient_name']} (DOB: {patient_info['dob']})
    AHS#: {patient_info['ahs_number']}

URGENT CLINICAL CONCERNS:
{patient_info['urgent_concerns']}

PRESENTING HISTORY:
{patient_info['history']}

EXAMINATION FINDINGS:
{patient_info['examination']}

INVESTIGATIONS:
{patient_info['urgent_investigations']}

WORKING DIAGNOSIS:
{patient_info['diagnosis']}

URGENCY JUSTIFICATION:
{patient_info['urgency_reason']}

Patient available: {patient_info['availability']}

Please contact: {patient_info['referring_phone']}

Dr. {patient_info['referring_doctor']}
CPSA#: {patient_info['cpsa_number']}"""
        return content

    def generate_surgical_referral_content(self, patient_info: Dict[str, Any]) -> str:
        """Generate surgical consultation referral content"""
        content = f"""{patient_info['referring_clinic']}
Dr. {patient_info['referring_doctor']}
{patient_info['referring_address']}

{datetime.now().strftime('%B %d, %Y')}

Dr. {patient_info['surgeon_name']}
{patient_info['surgical_specialty']}

RE: {patient_info['patient_name']} (DOB: {patient_info['dob']})
    AHS#: {patient_info['ahs_number']}

SURGICAL CONSULTATION REQUEST - {patient_info['urgency'].upper()}

INDICATION FOR SURGERY:
{patient_info['indication_details']}

SYMPTOM DURATION:
{patient_info['duration']}

CURRENT SYMPTOMS:
{patient_info['symptoms']}

IMAGING/INVESTIGATIONS:
{patient_info['imaging']}

PHYSICAL EXAMINATION:
{patient_info['surgical_exam']}

SURGICAL QUESTIONS:
1. {patient_info['question_1']}
2. {patient_info['question_2']}
3. {patient_info['question_3']}

Day surgery appropriate: {patient_info['day_surgery']}

Thank you for your surgical expertise.

Dr. {patient_info['referring_doctor']}
CPSA#: {patient_info['cpsa_number']}"""
        return content

    def generate_emergency_referral_content(self, patient_info: Dict[str, Any]) -> str:
        """Generate emergency department referral content"""
        content = f"""EMERGENCY REFERRAL TO SPECIALIST

FROM: {patient_info['ed_location']} Emergency Department
TO: {patient_info['specialty']} On-Call Service

{datetime.now().strftime('%B %d, %Y at %H:%M')}
Dr. {patient_info['ed_physician']}

IMMEDIATE SPECIALIST CONSULTATION REQUESTED

PATIENT: {patient_info['patient_name']} (DOB: {patient_info['dob']})
AHS#: {patient_info['ahs_number']}
CTAS: {patient_info['ctas']}

PRESENTING COMPLAINT:
{patient_info['chief_complaint']}

VITAL SIGNS:
BP: {patient_info['bp']} | HR: {patient_info['hr']} | Temp: {patient_info['temp']}
O2 Sat: {patient_info['o2sat']}% | Pain: {patient_info['pain']}/10

EXAMINATION FINDINGS:
{patient_info['ed_exam']}

INVESTIGATIONS IN ED:
{patient_info['ed_investigations']}

WORKING DIAGNOSIS:
{patient_info['ed_diagnosis']}

REASON FOR CONSULTATION:
{patient_info['consult_reason']}

Patient location: {patient_info['ed_location']} - Bed {patient_info['bed_number']}
Contact ED: {patient_info['ed_phone']}

Dr. {patient_info['ed_physician']}
Emergency Medicine
CPSA#: {patient_info['ed_cpsa']}"""
        return content

    def generate_followup_referral_content(self, patient_info: Dict[str, Any]) -> str:
        """Generate follow-up specialist referral content"""
        content = f"""{patient_info['referring_clinic']}
Dr. {patient_info['referring_doctor']}
{patient_info['referring_address']}

{datetime.now().strftime('%B %d, %Y')}

Dr. {patient_info['specialist_name']}
{patient_info['specialty']}

RE: {patient_info['patient_name']} (DOB: {patient_info['dob']})
    AHS#: {patient_info['ahs_number']}

FOLLOW-UP SPECIALIST CONSULTATION

Last seen: {patient_info['last_seen']}

INTERVAL HISTORY:
{patient_info['interval_history']}

CURRENT STATUS:
{patient_info['current_status']}

COMPLIANCE:
{patient_info['compliance']}

NEW INVESTIGATIONS:
{patient_info['new_investigations']}

CONCERNS REQUIRING REASSESSMENT:
1. {patient_info['concern_1']}
2. {patient_info['concern_2']}

QUESTIONS FOR THIS VISIT:
• {patient_info['followup_question_1']}
• {patient_info['followup_question_2']}

Thank you for continued care.

Dr. {patient_info['referring_doctor']}
CPSA#: {patient_info['cpsa_number']}"""
        return content

    def generate_sample_patient_data(self, referral_type: str) -> Dict[str, Any]:
        """Generate sample patient data for different referral types"""
        first_names = ["John", "Sarah", "Michael", "Jennifer", "David", "Lisa", "Robert", "Amanda"]
        last_names = ["Smith", "Johnson", "Williams", "Brown", "Jones", "Garcia", "Miller", "Davis"]

        patient_name = f"{random.choice(first_names)} {random.choice(last_names)}"
        age = random.randint(25, 80)
        gender = random.choice(["male", "female"])

        # Generate dates
        today = datetime.now()
        dob = today - timedelta(days=age * 365)

        specialty = random.choice(list(self.specialties.keys()))
        chief_complaint = random.choice(self.specialties[specialty])

        base_data = {
            'patient_name': patient_name,
            'age': age,
            'gender': gender,
            'dob': dob.strftime('%B %d, %Y'),
            'ahs_number': f"{random.randint(100000000, 999999999)}",
            'patient_phone': f"(780) {random.randint(200, 999)}-{random.randint(1000, 9999)}",
            'specialty': specialty,
            'chief_complaint': chief_complaint,
            'referring_doctor': f"{random.choice(first_names)} {random.choice(last_names)}",
            'referring_clinic': random.choice(self.clinics),
            'referring_address': f"{random.randint(100, 9999)} {random.choice(['Main', 'Alberta', '101', '102'])} St, Edmonton, AB",
            'referring_phone': f"(780) {random.randint(400, 499)}-{random.randint(1000, 9999)}",
            'referring_fax': f"(780) {random.randint(400, 499)}-{random.randint(1000, 9999)}",
            'consultant_name': f"{random.choice(first_names)} {random.choice(last_names)}",
            'consulting_clinic': random.choice(self.clinics),
            'consultant_address': f"{random.randint(100, 9999)} {random.choice(['University', 'Hospital', '103', '104'])} Ave, Edmonton, AB",
            'cpsa_number': f"{random.randint(10000, 99999)}",
            'bp': f"{random.randint(110, 140)}/{random.randint(70, 90)}",
            'hr': random.randint(60, 100),
            'temp': f"{random.uniform(36.0, 37.5):.1f}°C",
            'o2sat': random.randint(95, 100)
        }

        # Add specific data based on referral type
        if referral_type == "routine":
            base_data.update({
                'history': f"Patient presents with {random.randint(3, 24)}-month history of {chief_complaint}. Symptoms gradually worsening.",
                'pmh': "Hypertension, diabetes mellitus type 2",
                'medications': "Metformin 500mg BID, Lisinopril 10mg daily, ASA 81mg daily",
                'physical_exam': "Generally well-appearing. No acute distress.",
                'investigations': "Recent CBC, electrolytes normal. Imaging completed.",
                'impression': f"Rule out {specialty.lower()} pathology"
            })

        elif referral_type == "urgent":
            base_data.update({
                'urgent_concerns': f"Acute worsening of {chief_complaint} requiring urgent assessment",
                'history': f"24-48 hour history of rapidly worsening {chief_complaint}",
                'examination': f"Significant examination findings",
                'urgent_investigations': "Recent bloodwork and imaging - abnormal results",
                'diagnosis': f"Acute {chief_complaint}",
                'urgency_reason': "Risk of complications without timely intervention",
                'availability': "Any time within 48 hours"
            })

        elif referral_type == "surgical":
            base_data.update({
                'surgeon_name': base_data['consultant_name'],
                'surgical_specialty': 'General Surgery',
                'indication_details': f'Patient has {chief_complaint} requiring surgical assessment',
                'duration': f'{random.randint(1, 12)} months',
                'symptoms': f'Progressive {chief_complaint} with functional impairment',
                'imaging': 'CT scan completed - report attached',
                'surgical_exam': 'Examination consistent with clinical presentation',
                'question_1': 'Is surgical intervention indicated?',
                'question_2': 'What are the risks and benefits?',
                'question_3': 'Timeline for surgery if recommended?',
                'day_surgery': 'Yes',
                'urgency': random.choice(['ROUTINE', 'SEMI-URGENT'])
            })

        elif referral_type == "emergency":
            base_data.update({
                'ed_location': 'University of Alberta Hospital',
                'ed_physician': f"{random.choice(first_names)} {random.choice(last_names)}",
                'ed_phone': '(780) 407-8822',
                'ctas': random.choice(['2', '3']),
                'pain': random.randint(4, 8),
                'ed_exam': 'Significant findings requiring specialist input',
                'ed_investigations': 'Bloodwork, imaging completed in ED',
                'ed_diagnosis': f'Acute {chief_complaint}',
                'consult_reason': 'Specialist assessment and management required',
                'bed_number': f'{random.randint(1, 30)}',
                'ed_cpsa': f'{random.randint(10000, 99999)}'
            })

        elif referral_type == "followup":
            base_data.update({
                'specialist_name': base_data['consultant_name'],
                'last_seen': (datetime.now() - timedelta(days=random.randint(90, 180))).strftime('%B %Y'),
                'interval_history': 'Patient reports mixed response to treatment',
                'current_status': 'Stable but ongoing symptoms',
                'compliance': 'Good compliance with medications',
                'new_investigations': 'Recent bloodwork shows some improvement',
                'concern_1': 'Persistent symptoms despite treatment',
                'concern_2': 'Possible medication adjustment needed',
                'followup_question_1': 'Should current treatment be modified?',
                'followup_question_2': 'Any additional investigations needed?'
            })

        return base_data

    def generate_all_referral_images(self):
        """Generate all 5 types of medical referral images"""
        print("Generating Alberta Medical Referral Letter Images...")
        print("=" * 60)

        # Create output directory
        output_dir = "medical_referral_images"
        if not os.path.exists(output_dir):
            os.makedirs(output_dir)

        referral_configs = [
            ("Routine_Consultation_Referral", "routine", self.generate_routine_referral_content, "ROUTINE"),
            ("Urgent_Specialist_Referral", "urgent", self.generate_urgent_referral_content, "URGENT"),
            ("Surgical_Consultation_Referral", "surgical", self.generate_surgical_referral_content, "ROUTINE"),
            ("Emergency_Department_Referral", "emergency", self.generate_emergency_referral_content, "URGENT"),
            ("Follow-up_Specialist_Referral", "followup", self.generate_followup_referral_content, "ROUTINE")
        ]

        for i, (title, ref_type, content_func, urgency) in enumerate(referral_configs, 1):
            print(f"\n{i}. Generating {title.replace('_', ' ')}...")

            # Generate patient data
            patient_data = self.generate_sample_patient_data(ref_type)

            # Generate content
            content = content_func(patient_data)

            # Create image
            img = self.create_medical_document_image(title.replace('_', ' '), content, urgency)

            # Save image
            filename = f"{output_dir}/{i:02d}_{title}.png"
            img.save(filename, 'PNG', dpi=(300, 300))
            print(f"   ✓ Saved: {filename}")

        print(f"\n{'='*60}")
        print(f"All referral images generated successfully!")
        print(f"Images saved in: ./{output_dir}/")
        print(f"{'='*60}")

# Run the generator
if __name__ == "__main__":
    # Install required packages if not available
    try:
        from PIL import Image, ImageDraw, ImageFont
    except ImportError:
        print("Installing required packages...")
        import subprocess
        import sys
        subprocess.check_call([sys.executable, "-m", "pip", "install", "Pillow"])
        from PIL import Image, ImageDraw, ImageFont

    generator = MedicalReferralImageGenerator()
    generator.generate_all_referral_images()