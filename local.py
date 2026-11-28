# Utilizo la camara directamente sin enviar video a internet
from app import Pintor, cv2, np
p=Pintor()
camara=cv2.VideoCapture(0)
if not camara.isOpened():
    raise RuntimeError('No se pudo abrir la camara')
try:
    while True:
        ok,frame=camara.read()
        if not ok: break
        vista,lienzo,estado=p.procesar(cv2.cvtColor(frame,cv2.COLOR_BGR2RGB))
        pantalla=np.concatenate([vista,lienzo],axis=1)
        cv2.putText(pantalla,estado,(12,465),cv2.FONT_HERSHEY_SIMPLEX,.55,(0,120,120),2)
        cv2.imshow('AirCanvas | G guardar - E exportar - D deshacer - L limpiar - ESC salir',cv2.cvtColor(pantalla,cv2.COLOR_RGB2BGR))
        tecla=cv2.waitKey(1)&255
        if tecla==27: break
        if tecla==ord('g'): print(p.guardar())
        if tecla==ord('e'): print(p.exportar())
        if tecla==ord('d'): p.deshacer()
        if tecla==ord('l'): p.limpiar()
finally:
    camara.release()
    cv2.destroyAllWindows()
    p.detector.close()
