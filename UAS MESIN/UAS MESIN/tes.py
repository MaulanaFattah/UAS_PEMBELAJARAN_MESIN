
import cv2
import numpy as np
import os
import pickle
from tensorflow.keras.models import Sequential, load_model
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout
from tensorflow.keras.utils import to_categorical
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score

# ==================== KONFIGURASI ====================
DATASET_PATH = "dataset"
ICONS_PATH = "icons"
MODEL_PATH = "gesture_cnn_model.h5"
IMG_SIZE = 64
NUM_CLASSES = 6
SAMPLES_PER_CLASS = 100

# Mapping gestur ke ikon dan teks
GESTURE_MAPPING = {
    0: {"icon": "icon_1.jpg", "text": "Jempol", "expression": "Bagus!"},
    1: {"icon": "icon_2.jpg", "text": "Peace", "expression": "Damai"},
    2: {"icon": "icon_3.jpg", "text": "OK", "expression": "OK!"},
    3: {"icon": "icon_4.jpg", "text": "Rock", "expression": "Rock On!"},
    4: {"icon": "icon_5.jpg", "text": "Lima", "expression": "Stop/Lima"},
    5: {"icon": "icon_1.jpg", "text": "Tinju", "expression": "Semangat!"}
}

GESTURE_NAMES = {
    0: "Jempol (Thumbs Up)",
    1: "Peace (V Sign)",
    2: "OK",
    3: "Rock (Metal Sign)",
    4: "Lima (Open Hand)",
    5: "Tinju (Fist)"
}

# ==================== DATA COLLECTION ====================
def create_folders():
    """Buat folder dataset jika belum ada"""
    if not os.path.exists(DATASET_PATH):
        os.makedirs(DATASET_PATH)
    
    for i in range(NUM_CLASSES):
        class_path = os.path.join(DATASET_PATH, str(i))
        if not os.path.exists(class_path):
            os.makedirs(class_path)
            print(f"✓ Folder {class_path} dibuat")

def collect_dataset():
    """Collect data dari webcam"""
    print("\n" + "="*60)
    print("DATA COLLECTION MODE")
    print("="*60)
    
    create_folders()
    
    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    
    if not cap.isOpened():
        print("✗ Tidak dapat membuka webcam")
        return
    
    for class_id in range(NUM_CLASSES):
        print(f"\n{'='*60}")
        print(f"Kelas {class_id}: {GESTURE_NAMES[class_id]}")
        print(f"{'='*60}")
        print(f"Siapkan gesture '{GESTURE_NAMES[class_id]}'")
        print("Tekan SPASI untuk mulai capture")
        print("Tekan 's' untuk skip kelas ini")
        print("Tekan 'q' untuk keluar")
        
        # Tunggu input user
        waiting = True
        skip_class = False
        while waiting:
            ret, frame = cap.read()
            if not ret:
                break
            
            frame = cv2.flip(frame, 1)
            
            # Tampilkan instruksi
            cv2.putText(frame, f"Kelas {class_id}: {GESTURE_NAMES[class_id]}", 
                       (10, 30), cv2.FONT_HERSHEY_DUPLEX, 0.8, (0, 255, 0), 2)
            cv2.putText(frame, "Tekan SPASI untuk mulai", 
                       (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
            cv2.putText(frame, "Tekan 's' untuk skip | 'q' untuk keluar", 
                       (10, 110), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
            
            cv2.imshow("Data Collection", frame)
            
            key = cv2.waitKey(1) & 0xFF
            if key == ord(' '):
                waiting = False
            elif key == ord('s'):
                print(f"⊳ Kelas {class_id} di-skip")
                waiting = False
                skip_class = True
            elif key == ord('q'):
                cap.release()
                cv2.destroyAllWindows()
                return
        
        if skip_class:
            continue
        
        # Mulai capture
        print(f"▶ Mulai capture {SAMPLES_PER_CLASS} gambar...")
        
        # Countdown
        for countdown in range(3, 0, -1):
            ret, frame = cap.read()
            if not ret:
                break
            frame = cv2.flip(frame, 1)
            
            cv2.putText(frame, f"Mulai dalam: {countdown}", 
                       (frame.shape[1]//2 - 150, frame.shape[0]//2), 
                       cv2.FONT_HERSHEY_DUPLEX, 2, (0, 0, 255), 3)
            cv2.imshow("Data Collection", frame)
            cv2.waitKey(1000)
        
        count = 0
        while count < SAMPLES_PER_CLASS:
            ret, frame = cap.read()
            if not ret:
                break
            
            frame = cv2.flip(frame, 1)
            
            # Tampilkan progress
            progress = int((count / SAMPLES_PER_CLASS) * 100)
            cv2.putText(frame, f"Capturing: {count}/{SAMPLES_PER_CLASS} ({progress}%)", 
                       (10, 30), cv2.FONT_HERSHEY_DUPLEX, 0.8, (0, 255, 0), 2)
            cv2.putText(frame, f"Kelas: {GESTURE_NAMES[class_id]}", 
                       (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
            
            # Progress bar
            bar_width = int((count / SAMPLES_PER_CLASS) * (frame.shape[1] - 20))
            cv2.rectangle(frame, (10, 100), (frame.shape[1] - 10, 130), (50, 50, 50), -1)
            cv2.rectangle(frame, (10, 100), (10 + bar_width, 130), (0, 255, 0), -1)
            
            cv2.imshow("Data Collection", frame)
            
            # Simpan gambar
            img_path = os.path.join(DATASET_PATH, str(class_id), f"img_{count}.jpg")
            cv2.imwrite(img_path, frame)
            count += 1
            
            key = cv2.waitKey(50) & 0xFF
            if key == ord('q'):
                cap.release()
                cv2.destroyAllWindows()
                return
        
        print(f"✓ {count} gambar berhasil di-capture untuk kelas {class_id}")
    
    cap.release()
    cv2.destroyAllWindows()
    print("\n" + "="*60)
    print("✓ Data collection selesai!")
    print(f"Total: {NUM_CLASSES} kelas × {SAMPLES_PER_CLASS} gambar")
    print("="*60)

# ==================== DETEKSI KULIT ====================
def detect_skin(frame):
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    # Ubah batasan HSV agar lebih spesifik untuk tangan dan jari
    lower_skin = np.array([0, 20, 70], dtype=np.uint8)  # rentang warna kulit
    upper_skin = np.array([20, 255, 255], dtype=np.uint8)  # rentang warna kulit
    mask = cv2.inRange(hsv, lower_skin, upper_skin)
    
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
    mask = cv2.erode(mask, kernel, iterations=2)
    mask = cv2.dilate(mask, kernel, iterations=2)
    mask = cv2.GaussianBlur(mask, (3,3), 0)
    
    return mask

def find_hand_contour(mask):
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    max_contour = max(contours, key=cv2.contourArea)
    if cv2.contourArea(max_contour) < 5000:
        return None
    return max_contour

# ==================== LOAD DATASET ====================
def load_dataset():
    X = []
    y = []
    for class_id in range(NUM_CLASSES):
        class_path = os.path.join(DATASET_PATH, str(class_id))
        if not os.path.exists(class_path):
            continue
        image_files = [f for f in os.listdir(class_path) if f.lower().endswith(('.jpg', '.png', '.jpeg'))]
        for img_file in image_files:
            img_path = os.path.join(class_path, img_file)
            img = cv2.imread(img_path)
            if img is not None:
                img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
                X.append(img)
                y.append(class_id)
    X = np.array(X, dtype='float32') / 255.0
    y = to_categorical(y, NUM_CLASSES)
    return X, y

# ==================== CNN MODEL ====================
def build_cnn_model():
    model = Sequential([  
        Conv2D(32, (3,3), activation='relu', input_shape=(IMG_SIZE, IMG_SIZE, 3)),
        MaxPooling2D(2,2),
        Conv2D(64, (3,3), activation='relu'),
        MaxPooling2D(2,2),
        Conv2D(128, (3,3), activation='relu'),
        MaxPooling2D(2,2),
        Flatten(),
        Dense(128, activation='relu'),
        Dropout(0.5),
        Dense(NUM_CLASSES, activation='softmax')
    ])
    model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
    return model

# ==================== TRAINING MODEL ====================
def train_model():
    X, y = load_dataset()
    if len(X) == 0:
        print("✗ Tidak ada data! Pastikan folder dataset terisi")
        print("Gunakan menu 1 untuk collect data terlebih dahulu")
        return None

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
    
    model = build_cnn_model()
    model.summary()
    
    print("✓ Training model...")
    model.fit(X_train, y_train, epochs=20, batch_size=32, validation_data=(X_test, y_test))
    
    print("✓ Evaluasi model...")
    y_pred = model.predict(X_test)
    y_pred_classes = np.argmax(y_pred, axis=1)
    y_true_classes = np.argmax(y_test, axis=1)
    print(classification_report(y_true_classes, y_pred_classes, target_names=[GESTURE_MAPPING[i]["text"] for i in range(NUM_CLASSES)]))
    print(f"Akurasi: {accuracy_score(y_true_classes, y_pred_classes)*100:.2f}%")
    
    model.save(MODEL_PATH)
    print(f"✓ Model disimpan di {MODEL_PATH}")
    return model

# ==================== DETEKSI REAL-TIME ====================
class HandGestureDetector:
    def __init__(self, model_path=MODEL_PATH):
        if os.path.exists(model_path):
            self.model = load_model(model_path)
            print("✓ Model CNN dimuat!")
        else:
            print(f"✗ Model {model_path} tidak ditemukan!")
            print("Gunakan menu 2 untuk training model terlebih dahulu")
            self.model = None
        
        self.icons = {}
        self.load_icons()
        self.last_prediction = -1
        self.stable_count = 0
        self.confidence_threshold = 0.4
    
    def load_icons(self):
        for class_id in range(NUM_CLASSES):
            icon_name = GESTURE_MAPPING[class_id]["icon"]
            icon_path = os.path.join(ICONS_PATH, icon_name)
            if os.path.exists(icon_path):
                icon = cv2.imread(icon_path)
                if icon is not None:
                    self.icons[class_id] = cv2.resize(icon, (100,100))
    
    def preprocess_hand(self, hand_img):
        hand_img = cv2.resize(hand_img, (IMG_SIZE, IMG_SIZE))
        hand_img = hand_img.astype('float32') / 255.0
        return np.expand_dims(hand_img, axis=0)
    
    def predict_gesture(self, hand_img):
        if self.model is None:
            return -1, 0.0
        img = self.preprocess_hand(hand_img)
        probs = self.model.predict(img)[0]
        class_id = np.argmax(probs)
        confidence = probs[class_id]
        return class_id, confidence
    
    def draw_info_panel(self, frame, class_id, confidence):
        h, w = frame.shape[:2]
        overlay = frame.copy()
        cv2.rectangle(overlay, (5,5), (420,250), (40,40,40), -1)
        cv2.rectangle(overlay, (5,5), (420,250), (0,255,0), 3)
        frame = cv2.addWeighted(overlay, 0.85, frame, 0.15, 0)
        
        if class_id in self.icons:
            icon = self.icons[class_id]
            frame[15:115,15:115] = icon
        
        info = GESTURE_MAPPING.get(class_id, GESTURE_MAPPING[0])
        cv2.putText(frame, "GESTURE DETECTED", (130,30), cv2.FONT_HERSHEY_DUPLEX, 0.7, (255,255,255), 2)
        cv2.putText(frame, f"Gestur: {info['text']}", (130,70), cv2.FONT_HERSHEY_DUPLEX, 0.9, (0,255,0), 2)
        cv2.putText(frame, f"Ekspresi: {info['expression']}", (130,135), cv2.FONT_HERSHEY_DUPLEX, 0.9, (255,255,0), 2)
        bar_width = int(confidence*250)
        color = (0,255,0) if confidence>0.7 else (0,255,255) if confidence>0.5 else (0,165,255)
        cv2.rectangle(frame, (130,185), (130+bar_width,210), color, -1)
        cv2.putText(frame, f"{confidence:.1%}", (390,205), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,255), 2)
        return frame
    
    def run_realtime_detection(self):
        cap = cv2.VideoCapture(0)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        if not cap.isOpened():
            print("✗ Tidak dapat membuka webcam")
            return
        while True:
            ret, frame = cap.read()
            if not ret: break
            frame = cv2.flip(frame,1)
            skin_mask = detect_skin(frame)
            hand_contour = find_hand_contour(skin_mask)
            if hand_contour is not None:
                x,y,w_box,h_box = cv2.boundingRect(hand_contour)
                padding = 20
                x,y = max(0,x-padding), max(0,y-padding)
                x2, y2 = min(frame.shape[1], x+w_box+2*padding), min(frame.shape[0], y+h_box+2*padding)
                hand_roi = frame[y:y2, x:x2].copy()
                if hand_roi.size>0:
                    class_id, confidence = self.predict_gesture(hand_roi)
                    if confidence>self.confidence_threshold:
                        if class_id==self.last_prediction:
                            self.stable_count+=1
                        else:
                            self.stable_count=0
                            self.last_prediction=class_id
                        if self.stable_count>=5:
                            cv2.drawContours(frame,[hand_contour],-1,(0,255,0),3)
                            cv2.rectangle(frame,(x,y),(x2,y2),(0,255,0),3)
                            frame = self.draw_info_panel(frame,class_id,confidence)
            cv2.imshow("Hand Gesture Recognition CNN", frame)
            key = cv2.waitKey(1) & 0xFF
            if key==ord('q'): break
        cap.release()
        cv2.destroyAllWindows()

# ==================== MAIN ====================
def main():
    while True:
        print("\n" + "="*60)
        print("HAND GESTURE RECOGNITION SYSTEM")
        print("="*60)
        print("1. Collect Dataset (Webcam)")
        print("2. Training Model")
        print("3. Deteksi Real-time (Webcam)")
        print("4. Keluar")
        print("="*60)
        choice = input("Pilih menu (1-4): ").strip()
        
        if choice=='1':
            collect_dataset()
        elif choice=='2':
            train_model()
        elif choice=='3':
            detector = HandGestureDetector()
            if detector.model is not None:
                detector.run_realtime_detection()
        elif choice=='4':
            print("Terima kasih!")
            break
        else:
            print("Pilihan tidak valid")

if __name__=="__main__":
    main()
