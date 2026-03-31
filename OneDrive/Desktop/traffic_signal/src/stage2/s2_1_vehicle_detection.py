import os
import sys
import cv2
import numpy as np
from ultralytics import YOLO
from typing import List, Dict
import torch

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

class VehicleDetector:
    """YOLOv8 vehicle detection system"""
    
    def __init__(self, model_path: str = "data/models/yolov8n.pt"):
        self.model_path = model_path
        self.model = None
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        
        # Vehicle class IDs in COCO dataset
        self.vehicle_classes = {
            2: 'car',
            3: 'motorcycle',
            5: 'bus',
            7: 'truck'
        }
        
        print(f"Using device: {self.device}")
    
    def load_model(self):
        """Load YOLOv8 model"""
        if not os.path.exists(os.path.dirname(self.model_path)):
            os.makedirs(os.path.dirname(self.model_path), exist_ok=True)
        
        print(f"Loading YOLOv8n model...")
        self.model = YOLO('yolov8n.pt')  # This downloads if not present
        
        print("✅ YOLOv8 model loaded")
    
    def detect_vehicles(self, image_path: str, confidence: float = 0.5) -> List[Dict]:
        """Detect vehicles in image
        
        Args:
            image_path: Path to image file
            confidence: Confidence threshold
            
        Returns:
            List of detections with bounding boxes and classes
        """
        if self.model is None:
            self.load_model()
        
        # Run inference
        results = self.model(image_path, conf=confidence, device=self.device)
        
        detections = []
        
        for result in results:
            boxes = result.boxes
            
            for box in boxes:
                class_id = int(box.cls[0])
                
                # Only process vehicle classes
                if class_id in self.vehicle_classes:
                    x1, y1, x2, y2 = box.xyxy[0].tolist()
                    conf = float(box.conf[0])
                    
                    detection = {
                        'class_id': class_id,
                        'class_name': self.vehicle_classes[class_id],
                        'confidence': conf,
                        'bbox': [int(x1), int(y1), int(x2), int(y2)],
                        'center': [int((x1 + x2) / 2), int((y1 + y2) / 2)]
                    }
                    detections.append(detection)
        
        return detections
    
    def visualize_detections(self, image_path: str, output_path: str, confidence: float = 0.5):
        """Visualize detections on image
        
        Args:
            image_path: Input image path
            output_path: Output image path
            confidence: Confidence threshold
        """
        detections = self.detect_vehicles(image_path, confidence)
        
        # Load image
        image = cv2.imread(image_path)
        
        # Draw detections
        for det in detections:
            x1, y1, x2, y2 = det['bbox']
            conf = det['confidence']
            class_name = det['class_name']
            
            # Draw bounding box
            cv2.rectangle(image, (x1, y1), (x2, y2), (0, 255, 0), 2)
            
            # Draw label
            label = f"{class_name}: {conf:.2f}"
            cv2.putText(image, label, (x1, y1 - 10), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
        
        # Save output
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        cv2.imwrite(output_path, image)
        print(f"✅ Visualization saved to {output_path}")


class DeepSORTTracker:
    """Simplified tracking implementation"""
    
    def __init__(self):
        self.tracks = {}
        self.next_id = 0
        self.max_age = 30  # frames
    
    def update(self, detections: List[Dict]) -> List[Dict]:
        """Update tracker with new detections
        
        Args:
            detections: List of detections from current frame
            
        Returns:
            List of tracked objects with IDs
        """
        tracked_objects = []
        
        # Simple tracking based on position proximity
        for det in detections:
            center = det['center']
            
            # Find closest existing track
            closest_track_id = None
            min_distance = float('inf')
            
            for track_id, track in self.tracks.items():
                last_center = track['last_center']
                distance = np.sqrt((center[0] - last_center[0])**2 + 
                                 (center[1] - last_center[1])**2)
                
                if distance < min_distance and distance < 50:  # threshold
                    min_distance = distance
                    closest_track_id = track_id
            
            if closest_track_id is not None:
                # Update existing track
                track_id = closest_track_id
                self.tracks[track_id]['last_center'] = center
                self.tracks[track_id]['age'] = 0
            else:
                # Create new track
                track_id = self.next_id
                self.next_id += 1
                self.tracks[track_id] = {
                    'last_center': center,
                    'age': 0
                }
            
            tracked_obj = det.copy()
            tracked_obj['track_id'] = track_id
            tracked_objects.append(tracked_obj)
        
        # Age out old tracks
        tracks_to_remove = []
        for track_id, track in self.tracks.items():
            track['age'] += 1
            if track['age'] > self.max_age:
                tracks_to_remove.append(track_id)
        
        for track_id in tracks_to_remove:
            del self.tracks[track_id]
        
        return tracked_objects


def main():
    """Test vehicle detection"""
    print("\n" + "="*60)
    print("VEHICLE DETECTION MODULE TEST")
    print("="*60)
    
    detector = VehicleDetector()
    detector.load_model()
    
    print("\n✅ YOLOv8 model ready for vehicle detection")
    print("\nThis module will be used in Stage 2.4 integration")
    print("\nNext: Run s2_2_data_fusion.py")


if __name__ == "__main__":
    main()