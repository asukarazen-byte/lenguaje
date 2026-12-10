# seña. — Reconocimiento de Lengua de Señas Peruana (LSP)

Aplicación web para **escribir con el alfabeto dactilológico de la Lengua de Señas Peruana (LSP)** usando la cámara. Detecta las manos con MediaPipe, reconoce la letra que formas y, al mantenerla un instante, la escribe en un teclado en pantalla.

> **Cómo reconoce las letras:** no existe un modelo público y descargable del alfabeto LSP, así que seña. no trae uno inventado. El teclado aprende cada letra a partir de **muestras de referencia** grabadas en la propia web (unos 2 segundos por letra). Después compara la mano con esas muestras en tiempo real. Si la mano no se parece lo suficiente a ninguna letra entrenada, no escribe nada.

## Teclado dactilológico (uso rápido)

1. Pulsa **Activar cámara**.
2. En el teclado, cambia a **Entrenar** y pulsa **Entrenar pendientes**. Aparecerá cada letra sobre la cámara: haz su configuración del alfabeto LSP y mantenla 2 s. En las letras con movimiento (por ejemplo J, Ñ o Z), repite el movimiento mientras graba. Puedes entrenar también **Espacio** y **⌫ Borrar** con la forma de mano que prefieras.
3. Vuelve a **Escribir**. Haz una letra y mantenla hasta que el anillo de la cámara se complete: la letra se escribe. Para repetir una letra (por ejemplo «LL»), baja la mano o cambia de forma un momento y vuelve a hacerla.
4. Usa **Copiar** o **Leer en voz alta** con el texto.

Consejos de precisión:

- Graba cada letra en **2 o 3 tandas** («Añadir muestras»), moviendo un poco la mano de posición y de distancia.
- Si una letra no se reconoce, sube la **Tolerancia**. Si se confunden dos letras, bájala o añade muestras de esas dos.
- Las letras que en LSP se diferencian solo por la orientación o por el movimiento también se distinguen, porque el descriptor incluye la orientación de la mano y la trayectoria de los dedos.
- Funciona mejor cuando las muestras las graba la misma persona que deletrea. Un conjunto grabado por una persona sorda usuaria de LSP o por un intérprete sirve como referencia para otras personas, aunque con algo menos de precisión.

### Compartir o publicar un alfabeto entrenado

- **Exportar** descarga `alfabeto_lsp.json`. **Importar** lo carga en otro navegador o dispositivo.
- Para que la web publicada ya venga entrenada, copia ese archivo a `models/alfabeto_lsp.json` y en `models/manifest.json` pon `"alphabet": { "usePublished": true, ... }`. Si una persona entrena en su navegador, sus muestras locales tienen prioridad.
- Las letras del teclado se configuran en `alphabet.letters` (por defecto A–Z y Ñ). Puedes añadir «CH», «LL» o «RR» si tu referencia las usa como letras propias.
- Añade `?debug` a la URL para ver en `window.__senaLast` la distancia a la letra más cercana y el umbral.

### Cómo funciona el reconocimiento

- **Descriptor de 83 valores por instante:** 21 puntos de la mano (x, y, z) relativos a la muñeca y escalados por el tamaño de la mano (63), más la trayectoria de las puntas del índice y del meñique en los últimos 0,5 s (20). La mano izquierda se refleja para que coincida con la derecha.
- **Clasificador k-NN:** compara el descriptor con todas las muestras (media de las 3 más cercanas por tecla). Acepta la letra solo si la distancia está por debajo de un umbral automático (55 % de la distancia típica entre letras distintas, ajustable con la tolerancia) y si hay margen frente a la segunda candidata.
- **Escritura:** la letra debe mantenerse estable el tiempo configurado (0,8 s por defecto). No se repite hasta que la mano cambia.
- **Privacidad:** las muestras son coordenadas, no imágenes, y se guardan en `localStorage` de ese navegador.

## Qué hace

- Activa y detiene la cámara (WebRTC) y alterna entre cámara frontal y trasera.
- Detecta hasta **dos manos** con **MediaPipe Hand Landmarker** y dibuja los **21 puntos** de cada una y sus conexiones en tiempo real.
- Por mano muestra: dedos extendidos o flexionados, orientación de la palma, dirección de los dedos, movimiento, posición en el encuadre y coordenadas X, Y, Z de la muñeca. También dibuja la trayectoria reciente de la muñeca.
- Muestra manos detectadas, puntos seguidos, FPS, latencia de inferencia, confianza y estado del seguimiento.
- Usa la GPU (WebGL) y pasa automáticamente a la CPU (WASM) si la GPU no está disponible o falla.
- Teclado dactilológico LSP entrenable, con escritura por pulsación sostenida, copia y lectura en voz alta.
- (Avanzado) Convierte cada cuadro en un vector de 132 valores para un futuro **modelo de palabras** (señas completas con movimiento) en TensorFlow.js, e incluye un grabador de secuencias para construir ese conjunto de datos.

Todo se procesa en el navegador; no se envían imágenes a ningún servidor.

## Estructura

```
index.html            Estructura de la interfaz
styles.css            Diseño (oscuro, turquesa/azul, adaptable)
app.js                Cámara, detector, análisis, teclado dactilológico, modelo de palabras
models/
  manifest.json       Configuración: modelo de manos, alfabeto y modelo de palabras
  alfabeto_lsp.json   (opcional) alfabeto entrenado y exportado para publicarlo
  train_lsp.py        Script de entrenamiento (Keras → TensorFlow.js)
  lsp/                Aquí van model.json, los pesos y labels.json
assets/
  favicon.svg
README.md
```

## Ejecutar en local

La cámara solo funciona en un **contexto seguro** (`https://` o `http://localhost`). No abras `index.html` con doble clic (`file://`), porque los módulos y la cámara no funcionarán.

```bash
# Opción 1: Python
cd sena
python -m http.server 8000
# abre http://localhost:8000

# Opción 2: Node
npx serve .
```

Para probar en el móvil dentro de tu red local hace falta HTTPS. Lo más sencillo es publicarlo en GitHub Pages (abajo) o usar un túnel HTTPS.

## Publicar en GitHub Pages

1. Crea un repositorio (por ejemplo `sena`) y sube todos los archivos a la raíz de la rama `main`.
   ```bash
   git init && git add . && git commit -m "seña. v1.0.0"
   git branch -M main
   git remote add origin https://github.com/TU_USUARIO/sena.git
   git push -u origin main
   ```
2. En GitHub: **Settings → Pages → Build and deployment → Source: Deploy from a branch**, rama `main`, carpeta `/ (root)`.
3. Espera uno o dos minutos y abre `https://TU_USUARIO.github.io/sena/`.

Todas las rutas del proyecto son relativas, así que funciona dentro de la subcarpeta del repositorio.

### Evitar problemas de caché

GitHub Pages guarda los archivos en caché unos 10 minutos. Al publicar cambios:

- Sube el número de versión en `index.html` (`styles.css?v=1.1.1`, `app.js?v=1.1.1`) y en `APP_VERSION` dentro de `app.js`.
- `models/manifest.json`, el modelo y las etiquetas se piden con `?v=APP_VERSION`, así que también se renuevan.
- Si aun así ves la versión anterior, recarga sin caché (Ctrl+Shift+R).

## Dependencias externas

Se cargan desde CDN con versiones fijas:

| Recurso | Origen |
|---|---|
| MediaPipe Tasks Vision 0.10.14 (módulo JS + WASM) | `cdn.jsdelivr.net` |
| Modelo `hand_landmarker.task` (float16) | `storage.googleapis.com` |
| TensorFlow.js 4.22 (solo si hay un modelo LSP activo) | `cdn.jsdelivr.net` |

Si prefieres no depender de Google Storage para el modelo de manos, descarga `hand_landmarker.task`, guárdalo en `models/` y pon `"useLocal": true` en `models/manifest.json`.

## Compatibilidad

- Chrome y Edge (escritorio y Android): GPU con WebGL2; si no hay GPU, CPU.
- Safari iOS 16.4 o posterior: funciona con `playsinline`; el rendimiento depende del dispositivo.
- La resolución se limita a 640×480 y 30 FPS para mantener la fluidez en el móvil. El bucle usa `requestVideoFrameCallback` (con `requestAnimationFrame` como alternativa), procesa cada cuadro una sola vez y se pausa cuando la pestaña está oculta.

Errores que la interfaz explica: permiso denegado, cámara ocupada por otra app, sin cámara, página sin HTTPS, fallo al descargar MediaPipe o el modelo.

---

## Avanzado: modelo de palabras LSP (señas completas)

El teclado cubre el deletreo. Para reconocer **señas de palabras** (con movimiento, dos manos y expresión) hace falta un modelo entrenado con un corpus real. La web ya está preparada para integrarlo:

### 1. Formato de entrada (especificación `sena-v1`)

Cada cuadro produce **132 valores**: dos bloques de 66, primero la mano **derecha** y luego la **izquierda** del señante.

| Posición en el bloque | Contenido |
|---|---|
| 0 | 1 si la mano está presente, 0 si no |
| 1–2 | Muñeca X, Y en la imagen (0–1): ubicación de la mano en el espacio de la seña |
| 3–65 | 21 puntos × (x, y, z) relativos a la muñeca y divididos por la distancia muñeca–base del dedo medio: configuración de la mano independiente del tamaño y la distancia |

El modelo recibe una secuencia `[1, 30, 132]` y devuelve probabilidades por seña (softmax). La ventana se evalúa cada 5 cuadros. Solo se muestra un resultado si supera el umbral (80 % por defecto).

### 2. Datos necesarios

Para traducciones reales hace falta un **corpus de LSP** grabado y validado por la comunidad sorda:

- **Vocabulario inicial acotado**: entre 20 y 50 señas frecuentes (saludos, preguntas, necesidades básicas).
- **Muestras**: al menos 50 a 100 repeticiones por seña, idealmente más.
- **Diversidad**: 10 o más señantes distintos (edad, tamaño de manos, tono de piel, zurdos y diestros), varios fondos, iluminaciones y distancias, y cámaras frontal y trasera.
- **Validación**: cada etiqueta revisada por personas sordas usuarias de LSP o intérpretes certificados. Se recomienda coordinar con asociaciones de personas sordas del Perú y obtener consentimiento informado de cada participante.
- **Clase de reposo** (por ejemplo `_NINGUNA`): manos quietas o movimientos que no son señas, para que el modelo aprenda a no afirmar nada.
- **Separación por persona**: los señantes de validación y prueba no deben aparecer en el entrenamiento, para medir la generalización real.

Puedes usar la sección **«Captura de muestras para entrenamiento»** de la web para generar estos datos. Graba secuencias de puntos, no video.

### 3. Entrenar

```bash
python -m venv .venv && source .venv/bin/activate
pip install "tensorflow==2.15.*" "tensorflowjs==4.*" numpy scikit-learn
python models/train_lsp.py datos/*.json --out models/lsp
```

El script entrena una red LSTM y exporta `model.json`, los pesos `*.bin` y `labels.json` a `models/lsp/`. Usa `--mirror` solo para las señas que sean equivalentes al hacerse con la mano no dominante.

### 4. Activar en la web

En `models/manifest.json`:

```json
"lsp": { "enabled": true, ... }
```

Sube los archivos y la versión. En la sección avanzada, el estado pasará a «Modelo de palabras LSP activo». Las palabras reconocidas se añadirán al mismo texto del teclado.

Si exportas un *graph model* (por ejemplo desde un SavedModel), usa `"modelType": "graph"`.

### 5. Rostro y postura corporal

Algunas señas de LSP se distinguen por la expresión facial o por la ubicación respecto al cuerpo. La especificación `sena-v1` solo usa las manos. Para ampliarla:

1. Añade `PoseLandmarker` y/o `FaceLandmarker` del mismo paquete MediaPipe.
2. Agrega sus características a `frameFeatures()` (por ejemplo, la posición de las manos relativa a los hombros y la cara, y los *blendshapes* faciales relevantes).
3. Cambia `featureSpec` y `featuresPerFrame`, vuelve a capturar datos y reentrena. La app rechaza un modelo cuyo tamaño de entrada no coincida.

## Licencias

- MediaPipe: Apache 2.0.
- TensorFlow.js: Apache 2.0.
