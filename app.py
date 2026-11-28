import os, time, math, json, tempfile, urllib.request, threading
from collections import deque
import cv2
import numpy as np
import pandas as pd
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

# Descargo el modelo si todavia no existe
MODELO = os.path.join(os.path.dirname(__file__), 'hand_landmarker.task')
if not os.path.exists(MODELO):
    urllib.request.urlretrieve('https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task', MODELO)

class Pintor:
    def __init__(self):
        # Creo mis estructuras de datos
        self.puntos = deque(maxlen=2)
        self.revision = 0
        self.revision_enviada = -1
        self.lock = threading.RLock()
        self.ultimo_frame = None
        self.fps = 0.0
        self.longitud_total = 0.0
        self.ultimo_estado = 0.0
        self.estado = "Camara lista"
        self.trazos = []
        self.pila = []
        self.registros = []
        self.acciones = {(1,0,0,0):'Dibujar',(0,0,0,0):'Color',(1,1,0,0):'Grosor',(1,1,1,1):'Borrar',(1,0,0,1):'Deshacer'}
        self.colores = [(130,70,230),(20,170,140),(230,70,70),(40,100,230),(20,20,20)]
        self.grosores = [3,6,12]
        self.color = self.grosor = 0
        self.actual = None
        self.anterior = ''
        self.contador = 0
        self.timestamp = 0
        self.base = np.full((480,640,3),255,np.uint8)
        self.detector = None

    # Creo el detector solamente cuando se activa la camara web
    def iniciar_detector(self):
        if self.detector is not None:
            return
        self.detector = vision.HandLandmarker.create_from_options(vision.HandLandmarkerOptions(base_options=python.BaseOptions(model_asset_path=MODELO),running_mode=vision.RunningMode.VIDEO,num_hands=1))

    def terminar(self):
        if self.actual is not None:
            self.trazos.append(self.actual)
            self.pila.append(self.actual)
            self.registros.append({'accion':self.actual['tipo'],'longitud_px':self.actual['longitud']})
            self.actual = None
        self.puntos.clear()

    def deshacer(self):
        self.terminar()
        if self.pila:
            self.pila.pop()
            self.longitud_total -= self.trazos.pop()["longitud"]
            self.base.fill(255)
            self.revision += 1
            for t in self.trazos:
                for a,b in zip(t['puntos'],t['puntos'][1:]):
                    cv2.line(self.base,tuple(a),tuple(b),tuple(t['color']),t['grosor'],cv2.LINE_AA)
                if t['puntos']:
                    cv2.circle(self.base,tuple(t['puntos'][0]),max(1,t['grosor']//2),tuple(t['color']),-1)

    def limpiar(self):
        self.terminar()
        self.trazos.clear()
        self.pila.clear()
        self.base.fill(255)
        self.revision += 1
        self.longitud_total = 0.0

    def procesar(self, imagen, espejo=True, nube=False):
        # Trabajo con una imagen pequena para acelerar la deteccion
        inicio = time.perf_counter()
        if self.ultimo_frame is not None:
            frecuencia = 1 / max(inicio-self.ultimo_frame, 0.001)
            self.fps = frecuencia if not self.fps else .8*self.fps + .2*frecuencia
        self.ultimo_frame = inicio
        self.iniciar_detector()
        entrada = cv2.resize(imagen,(256,192) if nube else (320,240), interpolation=cv2.INTER_AREA)
        if espejo:
            entrada = cv2.flip(entrada,1)
        imagen = cv2.resize(entrada,(640,480))
        self.timestamp = max(self.timestamp+1,time.monotonic_ns()//1000000)
        resultado = self.detector.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB,data=entrada),self.timestamp)
        gesto = 'Sin mano'
        if resultado.hand_landmarks:
            p = [(v.x,v.y,v.z) for v in resultado.hand_landmarks[0]]
            dedos = tuple(int(math.dist(p[t],p[0])>1.12*math.dist(p[t-2],p[0])) for t in (8,12,16,20))
            gesto = self.acciones.get(dedos,'Pausa')
            for x,y,z in p:
                cv2.circle(imagen,(int(x*640),int(y*480)),4,(20,220,180),-1)
        if gesto != self.anterior:
            self.terminar()
            self.anterior = gesto
            self.contador = 1
        else:
            self.contador += 1
        if self.contador >= (1 if nube and gesto == 'Dibujar' else 2) and gesto in ('Dibujar','Borrar'):
            self.puntos.append((max(0,min(639,int(p[8][0]*640))),max(0,min(479,int(p[8][1]*480)))))
            punto = [int(sum(v[i] for v in self.puntos)/len(self.puntos)) for i in (0,1)]
            if self.actual is None:
                self.actual = {'tipo':gesto,'color':list(self.colores[self.color] if gesto=='Dibujar' else (255,255,255)),'grosor':self.grosores[self.grosor] if gesto=='Dibujar' else 35,'puntos':[],'longitud':0}
            t = self.actual
            if t['puntos']:
                anterior = t['puntos'][-1]
                distancia = math.dist(anterior,punto)
                t['longitud'] += distancia
                self.longitud_total += distancia
                cv2.line(self.base,tuple(anterior),tuple(punto),tuple(t['color']),t['grosor'],cv2.LINE_AA)
            else:
                cv2.circle(self.base,tuple(punto),max(1,t['grosor']//2),tuple(t['color']),-1)
            if not t['puntos'] or t['puntos'][-1] != punto:
                t['puntos'].append(punto)
                self.revision += 1
        elif self.contador == 2:
            if gesto=='Color': self.color=(self.color+1)%len(self.colores)
            elif gesto=='Grosor': self.grosor=(self.grosor+1)%len(self.grosores)
            elif gesto=='Deshacer': self.deshacer()
        longitud=max(0,self.longitud_total)
        estado=f'{gesto} | Grosor: {self.grosores[self.grosor]} px | Trazos: {len(self.trazos)+int(self.actual is not None)} | Longitud: {longitud:.1f} px'
        cv2.rectangle(imagen,(0,0),(640,40),(20,25,45),-1)
        cv2.putText(imagen,gesto,(12,28),cv2.FONT_HERSHEY_SIMPLEX,.8,(255,255,255),2)
        estado += f" | FPS recibidos: {self.fps:.1f} | Proceso: {(time.perf_counter()-inicio)*1000:.0f} ms"
        return imagen,(self.base if nube else self.base.copy()),estado

    def guardar(self):
        carpeta=tempfile.mkdtemp()
        png=os.path.join(carpeta,'AirCanvas.png')
        cv2.imwrite(png,cv2.cvtColor(self.base,cv2.COLOR_RGB2BGR))
        return png

    def exportar(self):
        self.terminar()
        carpeta=tempfile.mkdtemp()
        a,b=[os.path.join(carpeta,n) for n in ('trazos.json','registros.json')]
        with open(a,'w',encoding='utf-8') as f: json.dump(self.trazos,f,indent=2)
        pd.DataFrame(self.registros,columns=['accion','longitud_px']).to_json(b,orient='records',indent=2)
        return a,b

# Creo la interfaz web con Python
if __name__=='__main__':
    import gradio as gr
    pintores = {}
    acceso = threading.Lock()
    def obtener(request: gr.Request):
        with acceso:
            if request.session_hash not in pintores:
                pintores[request.session_hash] = Pintor()
            return pintores[request.session_hash]
    def video(imagen, request: gr.Request):
        p = obtener(request)
        # Si hay un fotograma en proceso, descarto el nuevo para evitar retrasos.
        if not p.lock.acquire(blocking=False):
            return gr.skip(), gr.skip()
        try:
            if imagen is None:
                p.terminar()
                p.estado_visual = 'Camara apagada'
                return None, p.base.copy()
            vista, lienzo, estado = p.procesar(imagen, espejo=False, nube=True)
            p.estado_visual = estado
            salida = gr.skip()
            if p.revision != p.revision_enviada:
                salida = lienzo.copy()
                p.revision_enviada = p.revision
            return cv2.resize(vista,(320,240), interpolation=cv2.INTER_AREA), salida
        finally:
            p.lock.release()
    def limpiar(request: gr.Request):
        p=obtener(request)
        with p.lock:
            p.limpiar(); return p.base.copy()
    def deshacer(request: gr.Request):
        p=obtener(request)
        with p.lock:
            p.deshacer(); return p.base.copy()
    def guardar(request: gr.Request):
        p=obtener(request)
        with p.lock: return p.guardar()
    def exportar(request: gr.Request):
        p=obtener(request)
        with p.lock: return p.exportar()
    def cerrar(request: gr.Request):
        with acceso:
            p=pintores.pop(request.session_hash,None)
        if p:
            with p.lock:
                if p.detector is not None:
                    p.detector.close()
    # Diseno mi estudio de dibujo con tarjetas y controles visuales
    css = """
    .gradio-container {background:radial-gradient(ellipse at top left,#252044 0%,#101322 45%,#0b1020 100%) !important;max-width:1500px !important;color:#edf0ff !important; padding:24px !important;}
    #hero {padding:26px 30px;border:1px solid #49436d;border-radius:24px;background:linear-gradient(115deg,#282044,#182c40);margin-bottom:8px;}
    .hero-top {display:flex;justify-content:space-between;align-items:center;gap:16px;flex-wrap:wrap;}
    .brand {display:flex;align-items:center;gap:16px;}
    .brand-icon {background:linear-gradient(135deg,#a78bfa,#5b36d8);border-radius:17px;width:58px;height:58px;display:grid;place-items:center;font-size:30px;color:white;}
    .eyebrow {font-size:11px;letter-spacing:2px;color:#b8a6ff;font-weight:700;}
    #hero h1 {font-size:36px;line-height:1.1;margin:5px 0;color:#fff;letter-spacing:-1.5px;}
    #hero p {color:#b9c5df;margin:12px 0 0;}
    .badge {border:1px solid #397c78;background:#143b40;color:#8df2d5;padding:8px 14px;border-radius:30px;font-size:12px;}
    #workspace {gap:14px;align-items:stretch;}
    .studio-card {background:#151c30 !important;border:1px solid #343e5a !important;border-radius:20px !important;padding:14px !important;min-width:0 !important;}
    .panel-title {display:flex;align-items:center;gap:10px;margin:0 0 8px;color:#f1f3ff;font-weight:700;font-size:15px;}
    .step {color:#b9a7ff;background:#30264d;border-radius:9px;padding:5px 8px;font-size:11px;}
    .panel-note {font-size:12px;color:#aab6d0;margin:0 0 10px;}
    #camara-web,#vista-web,#lienzo-web {border-radius:12px !important;overflow:hidden;}
    #camara-web .progress-bar,#camara-web .progress-text,#camara-web .eta-bar,#camara-web .timer,#vista-web .progress-bar,#vista-web .progress-text,#lienzo-web .progress-bar,#lienzo-web .progress-text {display:none !important;}
    .section-title {color:#eef1ff;font-size:17px;font-weight:700;margin:12px 0 6px;}
    .metric-grid {display:grid;grid-template-columns:repeat(auto-fit,minmax(125px,1fr));gap:10px;}
    .metric {background:#171f33;border:1px solid #36415b;border-radius:15px;padding:14px;min-width:0;}
    .metric small {display:block;color:#aab6d0;font-size:11px;text-transform:uppercase;letter-spacing:1px;}
    .metric strong {display:block;color:#f4f2ff;font-size:21px;margin-top:7px;overflow-wrap:anywhere;}
    .metric .live {color:#70e5c5;}
    .gesture-grid {display:grid;grid-template-columns:repeat(auto-fit,minmax(135px,1fr));gap:9px;}
    .gesture {border:1px solid #37405b;border-radius:14px;padding:13px;background:#171e31;color:#f0f2ff;}
    .gesture span {font-size:25px;display:block;margin-bottom:5px;}
     .gesture b {display:block;font-size:14px;color:#f0f2ff !important;} .gesture span {color:#b9a7ff !important;}.gesture small {color:#aab6d0;font-size:12px;}
    #actions button {border-radius:12px !important;min-height:48px;font-weight:700 !important;transition:filter .15s,transform .15s;}
    #actions button:hover {filter:brightness(1.15);transform:translateY(-2px);}
    #save-btn {background:linear-gradient(110deg,#7950e8,#a16bf4) !important;color:white !important;}
    #files {background:#151c30;border:1px solid #343e5a;border-radius:16px;padding:12px;}
    #metricas-web, #metricas-web .metric-grid, #metricas-web .metric, #metricas-web .metric strong {opacity:1 !important;animation:none !important;transition:none !important;filter:none !important;}
    #metricas-web .pending, #metricas-web .generating {opacity:1 !important;animation:none !important;}
    #metricas-web .progress-bar, #metricas-web .progress-text, #metricas-web .eta-bar, #metricas-web .timer, #metricas-web .loading {display:none !important;}
    .gesture-grid {grid-template-columns:repeat(6,minmax(0,1fr));}
    .gesture {display:grid;grid-template-columns:32px 1fr;column-gap:8px;align-items:center;padding:10px;}
    .gesture span {grid-row:span 2;margin:0;}.gesture small {grid-column:2;}
    @media(max-width:1000px){.gesture-grid{grid-template-columns:repeat(3,minmax(0,1fr));}}
    @media(max-width:700px){.gradio-container{padding:12px !important;}#hero{padding:18px;}#hero h1{font-size:28px;}}
    """
    import html
    def tarjetas(estado):
        partes = estado.split(' | ')
        datos = dict(x.split(': ',1) for x in partes[1:] if ': ' in x)
        items = [('Gesto',partes[0]),('Grosor',datos.get('Grosor','—')),('Trazos',datos.get('Trazos','—')),('Longitud',datos.get('Longitud','—')),('FPS',datos.get('FPS recibidos','—')),('Proceso',datos.get('Proceso','—'))]
        return '<div class="metric-grid">'+''.join('<div class="metric"><small>'+html.escape(k)+'</small><strong class="'+('live' if k in ('Gesto','FPS') else '')+'">'+html.escape(v)+'</strong></div>' for k,v in items)+'</div>'
    # Actualizo las tarjetas por separado, sin bloquear la transmision de video.
    def actualizar_metricas(request: gr.Request):
        p = obtener(request)
        texto = getattr(p, 'estado_visual', 'Cámara lista')
        if p.ultimo_frame is not None and time.perf_counter()-p.ultimo_frame > 2:
            texto = 'Cámara en pausa'
        if texto == getattr(p, 'estado_mostrado', None):
            return gr.skip()
        p.estado_mostrado = texto
        return tarjetas(texto)
    with gr.Blocks(title='AirCanvas Studio',theme=gr.themes.Soft(primary_hue='violet',secondary_hue='cyan',neutral_hue='slate'),css=css) as app:
        gr.HTML('<div id="hero"><div class="hero-top"><div class="brand"><div class="brand-icon">✦</div><div><div class="eyebrow">AIR CANVAS / ESTUDIO DIGITAL</div><h1>Tu mano es el pincel.</h1></div></div><div class="badge">● MediaPipe · Python</div></div><p>Explora, dibuja y crea en el aire. Activa tu cámara para comenzar.</p></div>')
        with gr.Row(elem_id='workspace'):
            with gr.Column(elem_classes=['studio-card'],scale=1):
                gr.HTML('<div class="panel-title"><span class="step">01</span> Cámara</div><p class="panel-note">Activa tu cámara y ubica tu mano.</p>')
                camara=gr.Image(sources=['webcam'],streaming=True,type='numpy',show_label=False,height=320,format='jpeg',elem_id='camara-web')
            with gr.Column(elem_classes=['studio-card'],scale=1):
                gr.HTML('<div class="panel-title"><span class="step">02</span> Seguimiento IA</div><p class="panel-note">21 puntos de referencia de tu mano.</p>')
                vista=gr.Image(show_label=False,interactive=False,height=320,format='jpeg',elem_id='vista-web')
            with gr.Column(elem_classes=['studio-card'],scale=1):
                gr.HTML('<div class="panel-title"><span class="step">03</span> Lienzo creativo</div><p class="panel-note">Tu obra aparece aquí en tiempo real.</p>')
                lienzo=gr.Image(value=np.full((480,640,3),255,np.uint8),show_label=False,interactive=False,height=320,format='jpeg',elem_id='lienzo-web')
        gr.HTML('<div class="section-title">Guía de gestos</div><div class="gesture-grid">'+''.join(f'<div class="gesture"><span>{icono}</span><b>{nombre}</b><small>{detalle}</small></div>' for icono,nombre,detalle in [('☝️','Dibujar','Dedo índice'),('✊','Cambiar color','Puño cerrado'),('✌️','Cambiar grosor','Dos dedos'),('✋','Borrar','Mano abierta'),('🤘','Deshacer','Índice y meñique'),('3','Pausar','Tres dedos (índice, medio y anular)')])+'</div>')
        gr.HTML('<div class="section-title">Rendimiento en vivo</div>')
        estado=gr.HTML(tarjetas('Cámara lista'),elem_id='metricas-web')
        reloj=gr.Timer(2.0)
        gr.HTML('<div class="section-title">Herramientas</div>')
        with gr.Row(elem_id='actions'):
            d=gr.Button('↶ Deshacer'); l=gr.Button('✕ Limpiar'); g=gr.Button('↓ Guardar PNG',variant='primary',elem_id='save-btn'); e=gr.Button('⇩ Exportar JSON')
        with gr.Accordion('Archivos y exportaciones',open=True):
            with gr.Row(elem_id='files'):
                png=gr.File(label='Dibujo PNG'); trazos=gr.File(label='Trazos JSON'); registros=gr.File(label='Registros JSON')
        camara.stream(fn=video,inputs=camara,outputs=[vista, lienzo],stream_every=0.12,time_limit=600,queue=True,concurrency_limit=1,show_progress="hidden")
        reloj.tick(actualizar_metricas,outputs=estado,queue=False,show_progress="hidden")
        d.click(deshacer,outputs=lienzo,show_progress="hidden"); l.click(limpiar,outputs=lienzo,show_progress="hidden")
        g.click(guardar,outputs=png); e.click(exportar,outputs=[trazos,registros])
        app.unload(cerrar)
    app.queue().launch(server_name='0.0.0.0',server_port=int(os.getenv('PORT','7860')))
