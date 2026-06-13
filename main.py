import cv2 

detector=cv2.CascadeClassifier(cv2.data.haarcascades+'haarcascade_frontalface_default.xml')

cap=cv2.VideoCapture(0)

while True: 
    ret,frame=cap.read()
    frame=cv2.flip(frame,1)

    gray=cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    faces=detector.detectMultiScale(gray,1.1,10)

    for idx, (x,y,w,h) in enumerate(faces): 
        cv2.rectangle(frame,(x,y),(x+w,y+h),(0,255,0),2)
        text=f"Person {idx+1}"
        text_size=cv2.getTextSize(text,cv2.FONT_HERSHEY_SIMPLEX,0.8,2)[0]
        text_x=x+(w-text_size[0])//2
        cv2.putText(frame,text,(text_x,y-40),cv2.FONT_HERSHEY_SIMPLEX,0.8,(255,0,0),1)
    
    cv2.putText(frame, f"Faces: {len(faces)}", (10,30), cv2.FONT_HERSHEY_SIMPLEX,1,(0,0,255),2)
    cv2.imshow("Face Detection",frame)

    if cv2.waitKey(1) & 0xFF==ord('q'):
        break 

cap.release()
cv2.destroyAllWindows()