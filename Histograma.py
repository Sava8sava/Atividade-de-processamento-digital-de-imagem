import numpy as np 
from PIL import Image
import seaborn as sns 
import matplotlib.pyplot as plt 

class Histograma:
    def __init__(self) -> None:
    
        self.img = None #<-imagem 
        self.img_arr = None #<- vetor dos valores f(x,y) de intensidade
        self.imag_arr_1d = None #<- conversão do vetor de intensidade para 1d por conveniência  
        self.histograma = None #<- Histograma da imagem  
        
    def calcular_histograma_img(self,img_path : str):
        self.img = Image.open(img_path).convert("L") #<- usa pillow para abrir a imagem 
        self.img_arr = np.array(self.img)
        self.imag_arr_1d = self.img_arr.flatten()
        self.histograma = self.calcular_frequencia(self.imag_arr_1d)

    def calcular_frequencia(self,arr,intervalo_intensidade = 256):
        histograma = [0] * intervalo_intensidade 
        if len(arr) != 0: 
            for pixel in arr:
                histograma[pixel] += 1
        return histograma 
     
class Equalização:
    def __init__(self,Histograma_img : Histograma) -> None:
        self.histograma = Histograma_img.histograma
        self.imag_arr_1d = Histograma_img.imag_arr_1d
        self.forma_original = Histograma_img.img_arr.shape 
        self.transformacao = [] #<-função de transformacao
        self.arr_equalizado = None #<-array das intensidade de T[(x,y)]
        self.img_equalizada = None #<- imagem propriamente dita
        self.histograma_equal = None #<-histograma dessa imagem 
        
        self.calcular_equalização()
        self.equalizar_histograma()
        self.criar_imagem_equalizada()
        self.calcular_histograma()

    def calcular_equalização(self):
        acum = 0
        sum_arr = sum(self.histograma)
        tam_arr = len(self.histograma)
        self.transformacao = [0] * tam_arr

        for i in range(tam_arr):
            prob = self.histograma[i]/sum_arr
            acum += prob
            self.transformacao[i] = round((tam_arr - 1) * acum)  

    def equalizar_histograma(self):
        #usando array de 1 dimensão
        self.arr_equalizado = np.take(self.transformacao,self.imag_arr_1d)
    
    def criar_imagem_equalizada(self):
        #transforma o array de 1d para suas dim originais 
        img_arr_2d = self.arr_equalizado.reshape(self.forma_original).astype(np.uint8)
        self.img_equalizada = Image.fromarray(img_arr_2d,mode="L")

    def calcular_histograma(self):
        aux = Histograma()
        self.histograma_equal = aux.calcular_frequencia(self.arr_equalizado)

class Especificacao:
    def __init__(self,histogrma_ps : Histograma,histogrma_pz : Histograma) -> None:
        self.histograma_original = histogrma_ps #<-histograma da imagem base 
        self.histograma_especificado = histogrma_pz #<- histograma alvo 
        self.arr_aux_h1 = self.histograma_original.imag_arr_1d
        self.histograma_esp = None 
        self.aux_hist = Histograma()

        self.transformacao = self.calcular_especificacao(
            self.histograma_original.histograma,
            self.histograma_especificado.histograma
        )
        
        self.arr_intensidades = self.aplicar_especificacao()
        self.histohrama_esp = self.aux_hist.calcular_frequencia(
                self.arr_intensidades.flatten()
        )

        self.new_img = Image.fromarray(self.arr_intensidades,mode = "L")
                
    def calcular_especificacao(self,histograma,histograma_alvo):
        #normalizamos os histogramas 
        cdf = np.cumsum(histograma)/sum(histograma)
        cdf_alvo = np.cumsum(histograma_alvo) / sum(histograma_alvo)

        transformacao = np.zeros(256,dtype=np.uint8)

        for i in range(len(transformacao)):
            diff = np.abs(cdf_alvo - cdf[i])
            z = np.argmin(diff)
            transformacao[i] = z 

        return transformacao

    def aplicar_especificacao(self):
        img_especificada = np.take(self.transformacao,self.arr_aux_h1).reshape(self.histograma_original.img_arr.shape)
        return img_especificada.astype(np.uint8)


class Main:
    def __init__(self) -> None:
        h1 = Histograma()
        h1.calcular_histograma_img("Ativ.Pratica.01_2025.2/Ativ.Pratica.01_2025.2/einstein.jpg")
        h2 = Histograma()
        h2.calcular_histograma_img("Ativ.Pratica.01_2025.2/Ativ.Pratica.01_2025.2/polen.png")
        e1 = Equalização(h1)
        e2 = Equalização(h2)
        esp = Especificacao(h1,h2)
        
        #imagem do einstein    
        self.plotar_histograma(h1.histograma,h1.img)
        #equalização da imagem 
        self.plotar_histograma(e1.histograma_equal,e1.img_equalizada)
        #imagem 
        self.plotar_histograma(h2.histograma,h2.img)
        self.plotar_histograma(esp.histohrama_esp,esp.new_img)

    def plotar_histograma(self, histograma,img = None,titulo="histograma da imagem"):
        intensidades = list(range(len(histograma)))
        
        fig, axes = plt.subplots(1,2,figsize = (10,4))

        if img is not None:
            axes[0].imshow(img,cmap="gray")
            axes[0].set_title("Imagem")
            axes[0].axis("off")

        sns.barplot(x=intensidades,y=histograma,color = "red",width = 1.0,ax =axes[1])
        axes[1].set_title(titulo) 
        axes[1].set_xlabel("intensidades(0-255)")
        axes[1].set_ylabel("frequencia")

        plt.tight_layout()
        plt.show()


if __name__ == "__main__":
    Main()
