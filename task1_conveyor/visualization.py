import cv2
import numpy as np

MINT = (165,231,66)
AMBER = (55,187,255)
WHITE = (246,243,231)
NAVY = (35,25,14)


def pixel_box(camera, box):
    x,y,w,h = box
    p = camera.world_to_image([[x,y],[x+w,y],[x+w,y+h],[x,y+h]])
    return (*p.min(0),*p.max(0))


def annotate(frame, camera, tracks, total, timestamp, fps, belt, speeds, points):
    w = frame.shape[1]
    scale = w/1280
    thick = max(1,round(2*scale))

    def text(label, x, y, color, size=.55):
        cv2.putText(frame,label,(int(x),int(y)),cv2.FONT_HERSHEY_SIMPLEX,
                    size*scale,color,thick if size>.6 else 1,cv2.LINE_AA)

    if len(points):
        for point in np.int32(camera.world_to_image(points)):
            cv2.circle(frame,tuple(point),2,MINT,-1)
    line = camera.world_to_image([[camera.line,0],[camera.line,camera.width]])
    cv2.line(frame,*np.int32(line),AMBER,thick,cv2.LINE_AA)
    active = [t for t in tracks if t.state=="confirmed"]
    for t in active:
        x,y,r,b = map(int,pixel_box(camera,t.bbox))
        cv2.rectangle(frame,(x,y),(r,b),MINT,thick)
        cv2.polylines(frame,[np.int32(camera.world_to_image(list(t.history)))],
                      False,AMBER,thick,cv2.LINE_AA)
        reading = speeds[t.id]
        speed = f"{reading['speed_mps']:.2f} m/s" if reading["valid"] else "N/A"
        warning = reading["status"] == "POSSIBLE_SLIP"
        color = AMBER if warning else MINT
        x = max(0,min(x,int(w-137*scale)))
        y = max(y,int(127*scale))
        cv2.rectangle(frame,(x,y-int(46*scale)),(x+int(137*scale),y),NAVY,-1)
        text(f"#{t.id:02}  {speed}",x+5*scale,y-26*scale,WHITE,.49)
        text(reading["status"].replace("_"," "),x+5*scale,y-7*scale,color,.42)
    cv2.rectangle(frame,(0,0),(w,int(76*scale)),NAVY,-1)
    cv2.line(frame,(0,int(76*scale)),(w,int(76*scale)),MINT,thick)
    text("Guardex EdgeVision",22*scale,34*scale,WHITE,.81)
    text("SYNTHETIC FOOTAGE",23*scale,59*scale,AMBER,.45)
    rate = f"{belt['belt_mps']:.2f} m/s" if belt["belt_valid"] else "N/A"
    for x,key,value in [(323,"TOTAL",str(total)),(425,"ACTIVE",str(len(active))),
                        (533,"BELT",rate),(712,f"CONF {belt['confidence']:.0%}",belt["state"]),
                        (900,"PROCESSING FPS",f"{fps:.1f}"),(1100,"VIDEO TIME",f"{timestamp:.2f} s")]:
        text(key,x*scale,25*scale,WHITE,.45)
        text(value,x*scale,59*scale,MINT,.83)

