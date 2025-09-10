import cv2 as c 
import mediapipe as mp 
import pyttsx3 as tts





engine = tts.init()

engine.setProperty('rate',130)
engine.setProperty('volume',1.0)

engine.say("I'm Your Lumina Boy, Albert")
engine.say("Please look at the Camera for the pre-drive evaluation")
engine.runAndWait()


#Initialize mediapipe
mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(
    static_image_mode=False, 
    max_num_faces=1, 
    refine_landmarks=True
) 
# 
mp_drawing = mp.solutions.drawing_utils
drawing_spec = mp_drawing.DrawingSpec( 
    thickness=1,
    circle_radius=1,
    color=(0,255,255)
)


cap = c.VideoCapture(0)

if not cap.isOpened():
    print("Error, Camera not Found")
    exit()

 
while True:
    ret,frame = cap.read()
    if not ret:
        break
    
    image = frame.copy()
    img_rgb = c.cvtColor(frame, c.COLOR_BGR2RGB)
    results = face_mesh.process(img_rgb)
    
    if results.multi_face_landmarks:
        h, w, _ = frame.shape
        face_landmarks = results.multi_face_landmarks[0]
        landmarks = face_landmarks.landmark
        coords = [(int(lm.x * w), int(lm.y * h)) for lm in landmarks]

        
        for face_landmarks in results.multi_face_landmarks:
            mp_drawing.draw_landmarks(
                image=image,
                landmark_list=face_landmarks,
                connections=mp_face_mesh.FACEMESH_TESSELATION,
                landmark_drawing_spec=drawing_spec
                
            )
              
    c.imshow("Lumina_Extract", image)
    if c.waitKey(1) & 0xFF == ord('q'):
        break
    
cap.release()
c.destroyAllWindows()    




