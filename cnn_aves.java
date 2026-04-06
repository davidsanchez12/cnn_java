import java.awt.Graphics2D;
import java.awt.image.BufferedImage;
import java.io.File;
import java.io.FileInputStream;
import java.io.FileOutputStream;
import java.io.IOException;
import java.io.ObjectInputStream;
import java.io.ObjectOutputStream;
import java.io.Serializable;
import java.util.ArrayList;
import java.util.List;
import java.util.Random;
import java.util.Scanner;
import javax.imageio.ImageIO;

public class cnn_aves {

    // ---Paso 1 Crear Contenedor de datos(el Tensor)
    public static class Tensor implements Serializable {
        private static final long serialVersionUID = 1L;
        
        // Atributos pueden ser de 2D o 3D
        public double[][][][] vol;
        public double[][] mat;

        // Constructor 1 recibe volumen en 4D
        public Tensor(double[][][][] vol) {
            this.vol = vol;
            this.mat = null; // Si es volumen, la matriz es nula
        }

        // Constructor 2 Recibe una matriz 2D
        public Tensor(double[][] mat) {
            this.vol = null; // Si es matriz el volumen es nulo
            this.mat = mat;
        }

        // Funcion para saber que tipo de datos llevamos dentro.
        // Devuelve true si el tensor fue inicializado con volumen en 4D
        public boolean isVolume() {
            return this.vol != null;
        }
    }
    //---------------FIN DE PASO 1---------------------

    // ═══════════════════════════════════════════════════
    // PASO 2: EL CONTRATO (INTERFACES Y SEQUENTIAL)
    // ═══════════════════════════════════════════════════
    // La interfaz garantiza el principio de inversion de dependencias
    /*
     * Toda capa que deseemos añadir a la red(Convolucion, Densa, RElu, etc.)
     * DEBE IMPLEMENTAR ESTOS TRES METODOS DE FORMA OBLIGATORIA
     */
    public interface Layer extends Serializable {
        Tensor forward(Tensor input);
        Tensor backward(Tensor gradOutput);
        void updateWeights(double lr);
    }

    /*
     * La clase sequential es nuestra red neuronal, su unica responsabilidad es
     * guardar una lista de capas y pasar el tensor de una capa a otra secuencialmente
     */
    public static class Sequential implements Serializable {
        private static final long serialVersionUID = 1L;
        
        public List<Layer> layers = new ArrayList<>();

        // Añade una nueva capa a la red
        public void add(Layer layer) {
            layers.add(layer);
        }

        // Ejecuta todas las capas en orden capa1 --> capa2 --> capa3
        public Tensor forward(Tensor x) {
            for (Layer layer : layers) {
                x = layer.forward(x);
            }
            return x;
        }

        // Ejecuta todas las capas en REVERSA: Capa 3 -> Capa 2 -> Capa 1
        public void backward(Tensor grad) {
            for (int i = layers.size() - 1; i >= 0; i--) { // Corregido a >= 0 para que aprenda la capa 1
                grad = layers.get(i).backward(grad);
            }
        }

        // Le dice a todas las capas que actualicen sus pesos
        public void updateWeights(double lr) {
            for (Layer layer : layers) {
                layer.updateWeights(lr);
            }
        }

        // ========================================================
        // METODOS PARA GUARDAR Y CARGAR EL CEREBRO
        // ========================================================
        public void guardarCerebro(String ruta) {
            try (ObjectOutputStream oos = new ObjectOutputStream(new FileOutputStream(ruta))) {
                oos.writeObject(this);
                System.out.println("\n💾 ¡CEREBRO DE AVES GUARDADO EXITOSAMENTE EN: " + ruta + "!");
            } catch (Exception e) {
                System.out.println("❌ Error al guardar el cerebro: " + e.getMessage());
            }
        }

        public static Sequential cargarCerebro(String ruta) {
            try (ObjectInputStream ois = new ObjectInputStream(new FileInputStream(ruta))) {
                System.out.println("🧠 ¡CEREBRO ENCONTRADO! Cargando conocimientos de ornitologia previos...");
                return (Sequential) ois.readObject();
            } catch (Exception e) {
                return null;
            }
        }
    }
    //======FIN DEL PASO 2========

    /* =======PASO 3 FUNCIONES SIN PESO(FLATTEN Y RELU)========================
     */
    /* Capa FLATTEN/(Aplanado), convierte un volumen de 4D(imagenes ) en una matriz de 2D plana.
     */
    public static class Flatten implements Layer {
        private static final long serialVersionUID = 1L;
        // Guardamos las dimensiones originales para poder reconstruir el 4D en el backward
        // transient para no guardar basura en el disco duro
        transient int cachedN, cachedC, cachedH, cachedW;

        @Override
        public Tensor forward (Tensor input){
            double [][][][] X = input.vol;
            cachedN = X.length;
            cachedC =X[0].length;
            cachedH =X[0][0].length;
            cachedW = X[0][0][0].length;

            // Como la imagen es de 28x28 el vector plano sera 1x28x28 = 784
            double [][] out = new double[cachedN][cachedC * cachedH * cachedW];
            
            for(int n=0; n<cachedN; n++){
                int idx =0;
                for(int c = 0; c<cachedC; c++){
                    for(int i =0; i < cachedH; i++){
                        for(int j =0; j < cachedW; j++){
                            out[n][idx++] = X[n][c][i][j];
                        }
                    }
                }
            }
            return new Tensor(out);
        }

        @Override
        public Tensor backward(Tensor gradOutput){
            double [][] dout = gradOutput.mat; // recibimos plano en 2D
            double [][][][] dX = new double[cachedN][cachedC][cachedH][cachedW]; //Reconstruimos en 4D
            //Ciclo For para calculos
            for(int n =0; n < cachedN; n++){
                int idx =0;
                for(int c = 0; c < cachedC; c++){
                    for(int i = 0; i < cachedH; i++){
                        for(int j =0; j < cachedW; j++){
                            dX[n][c][i][j] = dout[n][idx++];
                        }
                    }
                }
            }
            return new Tensor(dX);
        }
        @Override
        public void  updateWeights(double lr){}//No tiene nada que aprender
    }
    //=======FIN DE CAPA DE APLANADO===================

    /*Capa con funcion de activacion RELU, Reemplaza numeros negativos por 0 */
    //======INICIO CAPA RELU=============
    public static class ReLU implements Layer {
        private static final long serialVersionUID = 1L;
        transient Tensor cacheInput; //Recordamos quien era negativo para el backward

        @Override
        public Tensor forward(Tensor input){
            cacheInput = input;
            //ReLU pueded recibir imagenes 4D despues de una convolucion
            
            if(input.isVolume()){
                double[][][][] X = input.vol;
                int N = X.length, C =X[0].length, H = X[0][0].length, W = X[0][0][0].length;
                double[][][][] out = new double[N][C][H][W];

                //CICLO FOR
                for(int n =0; n<N; n++){
                     for(int c =0; c<C; c++){
                        for(int i =0; i<H; i++){
                            for(int j=0; j<W; j++){
                            out[n][c][i][j] = Math.max(0, X[n][c][i][j]); // la magia de ReLU
                            }
                        }
                     }
            }
            return new Tensor(out);
        }// O puede recibir planos en 2D (despues de una capa Densa)
        else{
            double[][] X = input.mat;
            int N =X.length, F =X[0].length;
            double[][] out = new double[N][F];

            for(int n =0; n<N; n++) for(int i =0; i<F; i++)
                out[n][i] = Math.max(0, X[n][i]);

            return new Tensor(out);
        }
    }

    @Override
    public Tensor backward(Tensor gradOutput){
        if(cacheInput.isVolume()){
            double[][][][] dout = gradOutput.vol;
            double[][][][] X = cacheInput.vol;
            int N= X.length, C = X[0].length, H = X[0][0].length, W= X[0][0][0].length;
            double[][][][]dX = new double[N][C][H][W];
                for(int n =0; n<N; n++) for(int c =0; c<C; c++) for(int i =0; i<H; i++) for(int j=0; j<W; j++)
                    dX[n][c][i][j] = dout[n][c][i][j] * (X[n][c][i][j] > 0 ? 1.0: 0.0); //Derivada de ReLU

                return new Tensor(dX);
        }
        else{
            double[][] dout = gradOutput.mat;
            double[][] X = cacheInput.mat;
            int N = X.length, F = X[0].length ;
            double[][] dX = new double[N][F];

            for(int n =0; n<N; n++) for(int i =0; i<F; i++)
                dX[n][i] = dout[n][i] * (X[n][i] > 0 ? 1.0 : 0.0);
            
            return new Tensor(dX);
        }
    }

    @Override public void updateWeights(double lr){} //No tiene pesos que Aprender
    }
    //============FIN PASO 3=====================================

    //=====================INICIO PASO 4===========================
    // CAPA INTELIGENTE (DENSE)
    /* Capa densa(fully conectada a Layer) conecta todas las entradas con las salidas. es la que realmente
       aprende(capas oculta)
    */
    public static class Dense implements Layer {
        private static final long serialVersionUID = 1L;
        //Declaramos variables de neuronas de entrada y salida
        int inF;
        int outF;

        //Decalaramos pesos y sesgo
        double [][]W; // pesos
        double[] b; // sesgos

        //Gradienes de los pesos y sesgos (transient para no guardar basura)
        transient double[][]dW;// gradientes de pesos
        transient double[]db;//gradientes de sesgos
        transient Tensor caheInput; // Guradamos la entrada para calcular el backward despues

        // Funcion Dense
        public Dense(int inFeatures, int outFeatures){
            this.inF = inFeatures;
            this.outF = outFeatures;
            this.W = new double[inF][outF];
            this.b = new double[outF];

            this.dW = new double[inF][outF];
            this.db = new double[outF];

            // Inicializacion de He/Xavier llenamos los pesos con numeros aleatorios pequeños para que el forward no sea lineal
            Random rng = new Random(42);
            double std = Math.sqrt(2.0/inF);
            for( int i = 0; i< inF; i++){
                for( int j = 0; j< outF; j++){
                    W[i][j]= rng.nextGaussian()*std;
                }
            }
        }
        
        @Override
        public Tensor forward(Tensor input){
            this.caheInput = input;
            double[][]X = input.mat;
            int N = X.length; // Tamaño del lote(batch size)

            double[][]out = new double[N][outF];

            // Producto curz entre matrices : Salida  = X * W * b
            for(int n =0; n<N; n++){
                for(int j =0; j<outF; j++){
                    double sum = 0;
                    for(int i =0; i<inF;i++){
                    sum+= X[n][i] * W[i][j];
                    }
                    out[n][j] = sum +b[j];
                }
            }
            return new Tensor(out);

        }
    
        @Override
        public Tensor backward(Tensor gradOutput){
            // Variables 1 error que viene de la capa de adelante y 2 entrada orginal que guardamos
            double[][]dout = gradOutput.mat;
            double[][]X = caheInput.mat;
            int N = X.length;
            
            // Reconstruimos la memoria caché si venimos de un guardado
            if (dW == null) { dW = new double[inF][outF]; db = new double[outF]; }

            //Se limpian gradientes a cero 
            for(int j = 0; j<outF; j ++){
                db[j] = 0.0;
                for(int i =0; i<inF; i++){
                    dW[i][j] = 0.0;
                }
            }

            double[][]dX = new double[N][inF]; // Error que pasaremos a la capa de atras

            for(int n =0; n<N; n++){
                for(int j =0; j<outF; j++){
                    double error = dout[n][j];
                    db[j] += error; // Gradiente del sesgo es simplemente la suma del mismo error
                    for(int i =0; i< inF; i++){
                        dW[i][j] += X[n][i]*error; // REGLA DE LA CADENA dW= Entrada * Error
                        dX[n][i]+= error*W[i][j];  // REGLA DE LA CADENA dX = Error *Peso
                    }
                }
            }
            return  new Tensor(dX); // dEVOLVEMOS EL ERROR A LA CAPA ANTERIOR
        }
        @Override
        public void updateWeights(double lr){
            //Ajustamos la red restando el error multiplicando por la taza de aprendizaje(lr)
            for(int j =0; j<outF; j++){
                b[j] -= lr *db[j];
                for(int i=0;i<inF; i++){
                    W[i][j]-= lr*dW[i][j]; // operacion para ajustar pesos 
                }
            }
        }
    }
    //====================FIN PASO 4=========================
    
    //============PASO 5 EL CASTIGO (DONDE LA RED APRENDE) (CROSS ENTROPY LOSS)=====================
    public static class CrossEntropyLoss{
         public double probs [][]; // Donde se guardan las probabilidades para el backward

        //Calculo de Softmax y luego el Loss (Castigo)
        public double computeLoss(Tensor logitsTensor, int[] targets){
            //Definicion de variables
            double[][] logits = logitsTensor.mat; //los numeros crudos de la red
            int N = logits.length;
            int numClasses = logits[0].length;
            probs = new double[N][numClasses];
            double loss = 0;
                
            for(int n =0; n<N; n++){
                //Truco para estabilidad se reta el maximo
                double maxVal = -Double.MAX_VALUE;
                for(double val: logits[n]) if(val >maxVal) maxVal = val;
                    
                //Aplicamos Softmax(Exponencial/suma de exponenciales)
                double sumExp = 0;
                for( int i=0; i<numClasses; i++){
                        probs[n][i] = Math.exp(logits[n][i] -maxVal);
                        sumExp += probs[n][i];
                }
                for(int i =0; i<numClasses; i++){
                        probs[n][i] /= sumExp; //Los porcentajes son reducidos entre 0.0 a 1.0
                }
                //Calculamos el castigo logaritmico para la clase correcta
                loss+= -Math.log(Math.max(probs[n][targets[n]], 1e-15));
                }
                return loss / N;
            }

            // Calcular gradiente inicial para el backpropagation
            public Tensor computeGradient(int[] targets){
            //DEFINICION DE VARIABLES 
                int N = probs.length;
                int numClasses = probs[0]. length;
                double [][] dLogits = new double[N][numClasses];
                for(int n = 0; n<N; n++){
                    for(int i = 0; i<numClasses; i++){
                    // Matemática pura: Gradiente = Probabilidad - Realidad
                    // Si la clase era la correcta, la Realidad es 1.0. Si no, es 0.0
                    double realidad = (i == targets[n]) ? 1.0:0.0 ;
                    dLogits[n][i] = (probs[n][i] -realidad)/N;
                    }
                }            
                return new Tensor(dLogits);
            }
        }

        //============PASO 6 REDUCCION DE IMAGEN (MAX POOL 2D)
        public static class MaxPool2D implements Layer{
            private static final long serialVersionUID = 1L;
            transient double [][][][] cacheMask;
            transient int cachedN, cachedC, cachedH, cachedW;

            @Override
            public  Tensor forward (Tensor input){
                double [][][][] X = input.vol;
                cachedN = X.length;
                cachedC = X[0].length;
                cachedH = X[0][0].length;
                cachedW = X[0][0][0].length;
                
                // REDUCIMOS IMAGEN A LA MITAD EXACTAMENTE
                int outH = cachedH/2;
                int outW = cachedW/2;

                double[][][][] out = new double[cachedN][cachedC][outH][outW];
                cacheMask = new double[cachedN][cachedC][cachedH][cachedW];
            for (int n = 0; n < cachedN; n++) {
                for (int c = 0; c < cachedC; c++) {
                    for (int i = 0; i < outH; i++) {
                        for (int j = 0; j < outW; j++) {
                            
                            double maxVal = -Double.MAX_VALUE; // Inicializamos con el número más pequeño posible
                            int maxI = -1; // Para guardar la coordenada Y del ganador
                            int maxJ = -1; // Para guardar la coordenada X del ganador

                            // Exploramos la ventana de 2x2
                            for (int ki = 0; ki < 2; ki++) {
                                for (int kj = 0; kj < 2; kj++) {
                                    
                                    // 1. Obtenemos el valor actual en la imagen original
                                    double valorActual = X[n][c][i*2 + ki][j*2 + kj];
                                    
                                    // 2. Si es el más grande que hemos visto en este 2x2, lo guardamos
                                    if (valorActual > maxVal) {
                                        maxVal = valorActual;
                                        maxI = i*2 + ki;
                                        maxJ = j*2 + kj;
                                    }
                                }
                            }
                            
                            // 3. Guardamos el número ganador en la nueva imagen reducida
                            out[n][c][i][j] = maxVal;
                            
                            // 4. Dejamos una "miga de pan" (1.0) para que el Backpropagation sepa quién ganó
                            cacheMask[n][c][maxI][maxJ] = 1.0;

                        }
                    }
                }
            }
            return new Tensor(out);
        }

        @Override
        public Tensor backward(Tensor gradOutput) {
            double[][][][] dout = gradOutput.vol;
            double[][][][] dX = new double[cachedN][cachedC][cachedH][cachedW];

            // El error solo fluye hacia el pixel que fue el ganador (donde la máscara es 1.0)
            for (int n = 0; n < cachedN; n++) {
                for (int c = 0; c < cachedC; c++) {
                    for (int i = 0; i < cachedH / 2; i++) {
                        for (int j = 0; j < cachedW / 2; j++) {
                            for (int ki = 0; ki < 2; ki++) {
                                for (int kj = 0; kj < 2; kj++) {
                                    if (cacheMask[n][c][i*2+ki][j*2+kj] == 1.0) {
                                        dX[n][c][i*2+ki][j*2+kj] = dout[n][c][i][j];
                                    }
                                }
                            }
                        }
                    }
                }
            }
            return new Tensor(dX);
        }

        @Override public void updateWeights(double lr) { /* No tiene pesos */ }
    }  
    //===============FIN PASO 6=============================

    // ═══════════════════════════════════════════════════
    // PASO 7: EL MONSTRUO FINAL (CONV 2D)
    // ═══════════════════════════════════════════════════
    /**
     * Esta es la capa responsable de "Ver". Extrae patrones usando filtros (Kernels).
     */
    public static class Conv2D implements Layer {
        private static final long serialVersionUID = 1L;
        int inC;  // Canales de la imagen de entrada (Ej: 1 si es blanco/negro)
        int outC; // Cuántos filtros queremos aplicar (Cada filtro buscará una forma distinta)
        int K;    // Tamaño del filtro (Ej: 3 significa un filtro de 3x3)
        
        double[][][][] W; // Los pesos de los filtros [Filtros][Canales_Entrada][K][K]
        double[] b;       // Los sesgos (Un sesgo por cada filtro)
        
        transient double[][][][] dW; // El gradiente de los filtros para aprender
        transient double[] db;       // El gradiente del sesgo
        transient Tensor cacheInput; // Guardamos la entrada para usarla en el backward

        public Conv2D(int inChannels, int outChannels, int kernelSize) {
            this.inC = inChannels;
            this.outC = outChannels;
            this.K = kernelSize;
            this.W = new double[outC][inC][K][K];
            this.b = new double[outC];
            this.dW = new double[outC][inC][K][K];
            this.db = new double[outC];

            // Inicialización He (Kaiming) especial para Convoluciones
            Random rng = new Random(42);
            double std = Math.sqrt(2.0 / (inC * K * K));
            for (int f = 0; f < outC; f++) {
                for (int c = 0; c < inC; c++) {
                    for (int i = 0; i < K; i++) {
                        for (int j = 0; j < K; j++) {
                            W[f][c][i][j] = rng.nextGaussian() * std;
                        }
                    }
                }
            }
        }

        @Override
        public Tensor forward(Tensor input) {
            this.cacheInput = input;
            double[][][][] X = input.vol;
            
            int N = X.length;
            int inH = X[0][0].length;
            int inW = X[0][0][0].length;
            
            // Calculamos el tamaño de la imagen de salida.
            // Una convolución sin "padding" reduce un poco la imagen (ej: 5x5 con filtro 3x3 saca una 3x3)
            int outH = inH - K + 1;
            int outW = inW - K + 1;
            
            double[][][][] out = new double[N][outC][outH][outW];

            // LOS 6 BUCLES DE LA CONVOLUCIÓN
            for (int n = 0; n < N; n++) {               // 1. Por cada imagen en el lote
                for (int f = 0; f < outC; f++) {        // 2. Por cada filtro
                    for (int i = 0; i < outH; i++) {    // 3. Eje Y de la imagen de salida
                        for (int j = 0; j < outW; j++) { // 4. Eje X de la imagen de salida
                            
                            double sum = 0;
                            // Recorremos la ventana del tamaño del filtro en la imagen original
                            for (int c = 0; c < inC; c++) {      // 5. Por cada canal (R, G, B o gris)
                                for (int ki = 0; ki < K; ki++) { // 6. Eje Y del filtro
                                    for (int kj = 0; kj < K; kj++) { // 7. Eje X del filtro
                                        // ¡El corazón matemático de la IA!
                                        sum += X[n][c][i + ki][j + kj] * W[f][c][ki][kj];
                                    }
                                }
                            }
                            out[n][f][i][j] = sum + b[f]; // Guardamos el resultado de aplicar el filtro
                        }
                    }
                }
            }
            return new Tensor(out);
        }

        @Override
        public Tensor backward(Tensor gradOutput) {
            double[][][][] dout = gradOutput.vol;
            double[][][][] X = cacheInput.vol;
            
            int N = X.length;
            int inH = X[0][0].length;
            int inW = X[0][0][0].length;
            int outH = inH - K + 1;
            int outW = inW - K + 1;

            // Limpiamos memoria para los nuevos gradientes (Reconstruido si venimos de un guardado)
            if (dW == null) { dW = new double[outC][inC][K][K]; db = new double[outC]; }
            else {
                for(int f=0; f<outC; f++) { db[f] = 0; for(int c=0; c<inC; c++) for(int i=0; i<K; i++) for(int j=0; j<K; j++) dW[f][c][i][j] = 0; }
            }
            
            double[][][][] dX = new double[N][inC][inH][inW];

            for (int n = 0; n < N; n++) {
                for (int f = 0; f < outC; f++) {
                    for (int i = 0; i < outH; i++) {
                        for (int j = 0; j < outW; j++) {
                            
                            double errorPixel = dout[n][f][i][j];
                            db[f] += errorPixel; // El error afecta directamente al sesgo
                            
                            for (int c = 0; c < inC; c++) {
                                for (int ki = 0; ki < K; ki++) {
                                    for (int kj = 0; kj < K; kj++) {
                                        // dW: Acomodamos el peso basado en qué tanto aportó a la entrada X original
                                        dW[f][c][ki][kj] += X[n][c][i + ki][j + kj] * errorPixel;
                                        
                                        // dX: Le pasamos la culpa (error) a la capa anterior usando el valor del peso
                                        dX[n][c][i + ki][j + kj] += errorPixel * W[f][c][ki][kj];
                                    }
                                }
                            }
                        }
                    }
                }
            }
            return new Tensor(dX);
        }

        @Override
        public void updateWeights(double lr) {
            for (int f = 0; f < outC; f++) {
                b[f] -= lr * db[f];
                for (int c = 0; c < inC; c++) {
                    for (int i = 0; i < K; i++) {
                        for (int j = 0; j < K; j++) {
                            W[f][c][i][j] -= lr * dW[f][c][i][j];
                        }
                    }
                }
            }
        }
    }
    //=======================FIN PASO 7=====================


// ═══════════════════════════════════════════════════
    // PASO 8: PROGRAMA PRINCIPAL LECTOR DE CARPETAS (RGB INCLUIDAS)
    // ═══════════════════════════════════════════════════
    public static void main(String[] args) throws IOException {
        System.out.println("--- Iniciando Red de Clasificacion de Aves a COLOR (5 Especies) ---\n");

        // Ruta de carpeta de entrenamiento y el .dat para que no se entrene cada vez que se ejecuta
        String rutaDatasetTrain = "C:\\Users\\venta\\Desktop\\UNAH\\I PAC 2026\\INTELIGENCIA ARTIFICIAL\\PROYECTO\\train";
        // creacion del cerebro
        String rutaCerebro = "C:\\Users\\venta\\Desktop\\UNAH\\I PAC 2026\\INTELIGENCIA ARTIFICIAL\\PROYECTO\\cerebro_aves.dat";

        System.out.println("1. Preparando la Arquitectura de la CNN...");
        Sequential miRed = Sequential.cargarCerebro(rutaCerebro);
        boolean necesitaEntrenar = false;

        if (miRed == null) {
            System.out.println("No se encontro un modelo previo. Construyendo uno nuevo...");
            miRed = new Sequential();
            //Primera capa convolucional con su funcion de activacion ReLU(Esta detecta los patrones mas basicos)
            miRed.add(new Conv2D(3, 8, 3));  //Entran 3 CANALES (Rojo, Verde, Azul) y saca 8 filtros
            miRed.add(new ReLU());
            //Primera capa de Pooling, reduce la imagen a la mitad           
            miRed.add(new MaxPool2D());   
            //Segunda Capa convolucional (detecta formas completas) con su funcion de activacion para la siguiente capa
            miRed.add(new Conv2D(8, 16, 3)); // Recibe 8 y saca 16 filtros
            miRed.add(new ReLU());        
            //Segunda capa de Pooling hacemos otra reduccion a la mitad   
            miRed.add(new MaxPool2D());    
            //Capa de aplanado para la capa Fully Conected  
            miRed.add(new Flatten()); 
            //Capa Fully conected con 64 Neuronas ocultas dirigidas a las salidas       
            miRed.add(new Dense(3136, 128));   // Matematicas: 16 filtros * 14x14 pixeles = 2074 entradas
            miRed.add(new ReLU());
            //Capa de Salida con 5 Neuronas           
            miRed.add(new Dense(128, 5));     // 5 Salidas estrictamente para las 5 aves
            necesitaEntrenar = true;
        }

        CrossEntropyLoss criterio = new CrossEntropyLoss();

        System.out.println("2. Leyendo directorios e imagenes...");
        
        File dirPrincipal = new File(rutaDatasetTrain);
        File[] carpetasClases = dirPrincipal.listFiles(File::isDirectory);
        
        if (carpetasClases == null || carpetasClases.length != 5) {
            System.out.println("ERROR: La carpeta debe contener exactamente 5 subcarpetas. Revisa la ruta.");
            return;
        }

        List<String> nombresClases = new ArrayList<>();
        List<double[][][]> listaImagenes = new ArrayList<>();
        List<Integer> listaEtiquetas = new ArrayList<>();

        int maxPorClase = 80; 
        int totalCargadas = 0;

        for (int idClase = 0; idClase < carpetasClases.length; idClase++) {
            File carpeta = carpetasClases[idClase];
            nombresClases.add(carpeta.getName()); 
            
            File[] fotos = carpeta.listFiles((dir, name) -> name.toLowerCase().endsWith(".jpg") || name.toLowerCase().endsWith(".png"));
            int cargadasEnClase = 0;
            //Lectura de imagenes RGB
            if (fotos != null) {
                for (File foto : fotos) {
                    if (cargadasEnClase >= maxPorClase) break;
                    try {
                        BufferedImage original = ImageIO.read(foto);
                        //Leemos en RGB y recortamos imagen
                        BufferedImage recortada = new BufferedImage(64, 64, BufferedImage.TYPE_INT_RGB);
                        Graphics2D g = recortada.createGraphics();
                        g.drawImage(original, 0, 0, 64, 64, null);
                        g.dispose();
                        
                        // Matriz de 3 canales
                        double[][][] matrizImagen = new double[3][64][64];
                        for (int i = 0; i < 64; i++) {
                            for (int j = 0; j < 64; j++) {
                                int rgb = recortada.getRGB(j, i);
                                int r = (rgb >> 16) & 0xFF;
                                int gr = (rgb >> 8) & 0xFF;
                                int b = rgb & 0xFF;
                                
                                matrizImagen[0][i][j] = r / 255.0;  // Rojo
                                matrizImagen[1][i][j] = gr / 255.0; // Verde
                                matrizImagen[2][i][j] = b / 255.0;  // Azul
                            }
                        }
                        listaImagenes.add(matrizImagen);
                        listaEtiquetas.add(idClase);
                        cargadasEnClase++;
                        totalCargadas++;
                    } catch (Exception e) {
                        // Ignorar imagen corrupta
                    }
                }
            }
            System.out.println(" - " + carpeta.getName() + ": " + cargadasEnClase + " imagenes de aves cargadas.");
        }
        
        System.out.println("¡Exito! Se cargaron " + totalCargadas + " imagenes a color en total.");
        
        // Empaquetar todo en el Tensor de Entrenamiento
        double[][][][] X_datos = new double[totalCargadas][3][64][64];
        int[] Y_etiquetas = new int[totalCargadas];
        for(int i = 0; i < totalCargadas; i++) {
            X_datos[i] = listaImagenes.get(i);
            Y_etiquetas[i] = listaEtiquetas.get(i);
        }
        Tensor tensorEntrada = new Tensor(X_datos);

        System.out.println("\n3. Fase de aprendizaje...");
        if (necesitaEntrenar) {
            int epocas = 200;
            double learningRate = 0.05;

            for (int epoch = 1; epoch <= epocas; epoch++) {
                Tensor predicciones = miRed.forward(tensorEntrada);
                double loss = criterio.computeLoss(predicciones, Y_etiquetas);
                Tensor gradienteInicial = criterio.computeGradient(Y_etiquetas);
                
                miRed.backward(gradienteInicial);
                miRed.updateWeights(learningRate);
                
                if (epoch % 5 == 0 || epoch == 1) {
                    System.out.printf("Epoca %02d | Error (Loss): %.4f%n", epoch, loss);
                }
            }
            // Guardamos la cnn
            miRed.guardarCerebro(rutaCerebro);
        } else {
            System.out.println("Omitiendo entrenamiento. La red ya esta construida");
        }

        // ========================================================
        // PRUEBA FINAL: CLASIFICAR UNA IMAGEN EXTERNA (DEL USUARIO)
        // ========================================================
        System.out.println("\n--- PRUEBA DE PREDICCION (IMAGEN EXTERNA) ---");
        System.out.println("Escribe la ruta completa de la foto del ave que quieres probar");
        System.out.println("(Ejemplo: C:\\Users\\Desktop\\mi_pajaro.jpg)");
        
        Scanner scanner = new Scanner(System.in);
        System.out.print("> ");
        
        String rutaPrueba = scanner.nextLine();
        File archivoPrueba = new File(rutaPrueba);
        if (!archivoPrueba.exists() || !archivoPrueba.isFile()) {
            System.out.println("ERROR: No se pudo encontrar la imagen en la ruta especificada.");
            return;
        }

        try {
            // 1. Leer y preparar la imagen en COLOR
            BufferedImage originalPrueba = ImageIO.read(archivoPrueba);
            BufferedImage recortadaPrueba = new BufferedImage(64, 64, BufferedImage.TYPE_INT_RGB);
            Graphics2D gPrueba = recortadaPrueba.createGraphics();
            gPrueba.drawImage(originalPrueba, 0, 0, 64, 64, null);
            gPrueba.dispose();
            
            double[][][][] X_prueba = new double[1][3][64][64];
            for (int i = 0; i < 64; i++) {
                for (int j = 0; j < 64; j++) {
                    int rgb = recortadaPrueba.getRGB(j, i);
                    int r = (rgb >> 16) & 0xFF;
                    int gr = (rgb >> 8) & 0xFF;
                    int b = rgb & 0xFF;
                    
                    X_prueba[0][0][i][j] = r / 255.0;
                    X_prueba[0][1][i][j] = gr / 255.0;
                    X_prueba[0][2][i][j] = b / 255.0;
                }
            }
            
            Tensor tensorPrueba = new Tensor(X_prueba);
            
            // 2. Pedirle a la red que clasifique la imagen
            Tensor prediccionCruda = miRed.forward(tensorPrueba);
            
            // 3. Aplicar Softmax para obtener porcentajes
            double[] porcentajes = new double[5];
            double sumaExp = 0;
            double maxNum = -Double.MAX_VALUE;
            for (double val : prediccionCruda.mat[0]) if (val > maxNum) maxNum = val;
            for (int i=0; i<5; i++) {
                porcentajes[i] = Math.exp(prediccionCruda.mat[0][i] - maxNum);
                sumaExp += porcentajes[i];
            }
            
            int claseGanadora = -1;
            double mayorConfianza = 0.0;
            
            for (int i = 0; i < 5; i++) {
                porcentajes[i] /= sumaExp;
                if (porcentajes[i] > mayorConfianza) {
                    mayorConfianza = porcentajes[i];
                    claseGanadora = i;
                }
            }

            // 4. Mostrar los resultados
            System.out.println("\nANALIZANDO IMAGEN...");
            System.out.printf("Confianza de la RED: %.2f%%%n", (mayorConfianza * 100));
            
            if (mayorConfianza >= 0.73) {
                String nombrePredicho = nombresClases.get(claseGanadora);
                System.out.println("LA RED PREDICE: ¡Es un(a) " + nombrePredicho + "!");
            } else {
                System.out.println("LA RED PREDICE: Ave DESCONOCIDA (No supera el umbral de seguridad de 73%).");
            }
            
        } catch (Exception e) {
            System.out.println("ERROR: Ocurrio un problema al procesar la imagen. Asegurate de que sea un .jpg o .png valido.");
        }
    }
}