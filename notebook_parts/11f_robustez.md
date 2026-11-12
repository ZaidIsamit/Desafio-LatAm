## 10.3 Robustez ante condiciones reales

El firmante de test es una persona nueva, y una cámara real produce errores. Se perturban los landmarks **crudos** del firmante no visto en cada fold LOSO y se mide el acierto:
- **Manos no detectadas:** fotogramas en que MediaPipe pierde la mano.
- **Ruido:** temblor de los puntos.
- **Velocidad:** firmar más rápido o más lento.
- **Cámara inclinada:** rotación de la imagen.
