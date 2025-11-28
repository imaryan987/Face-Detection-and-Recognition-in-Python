import face_recognition
import cv2
import os

# Paths
KNOWN_FACES_DIR = "known_faces"
UNKNOWN_FACES_DIR = "unknown_faces"

# Load known faces
known_faces_encodings = []
known_faces_names = []

print("Loading known faces...")
for filename in os.listdir(KNOWN_FACES_DIR):
    if filename.endswith((".jpg", ".png")):
        image_path = os.path.join(KNOWN_FACES_DIR, filename)
        image = face_recognition.load_image_file(image_path)
        encodings = face_recognition.face_encodings(image)
        if encodings:
            known_faces_encodings.append(encodings[0])
            known_faces_names.append(os.path.splitext(filename)[0])
        else:
            print(f"No face found in {filename}")

# Process unknown faces
print("Processing unknown faces...")
for filename in os.listdir(UNKNOWN_FACES_DIR):
    if filename.endswith((".jpg", ".png")):
        image_path = os.path.join(UNKNOWN_FACES_DIR, filename)
        image = face_recognition.load_image_file(image_path)
        face_locations = face_recognition.face_locations(image)
        face_encodings = face_recognition.face_encodings(image, face_locations)

        for (top, right, bottom, left), face_encoding in zip(face_locations, face_encodings):
            matches = face_recognition.compare_faces(known_faces_encodings, face_encoding)
            name = "Unknown"

            if True in matches:
                match_index = matches.index(True)
                name = known_faces_names[match_index]

            # Draw rectangle and label on image
            cv2.rectangle(image, (left, top), (right, bottom), (0, 255, 0), 2)
            cv2.putText(image, name, (left, top-10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

        # Show the result
        image_bgr = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
        cv2.imshow(f"Result - {filename}", image_bgr)
        cv2.waitKey(0)
        cv2.destroyAllWindows()
