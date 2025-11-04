#Arthur Patrocínio Neves
#Diogo Henrique de Souza Costa
#Grupo 14

import csv
import tkinter as tk
from tkinter import BOTH, END, LEFT, RIGHT, X, Y, Button, Canvas, Frame, Label, filedialog, messagebox, Listbox, Scrollbar, Toplevel
from tkinter import ttk
from PIL import Image, ImageTk
import cv2
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.widgets import RectangleSelector
from scipy.io import loadmat
import numpy as np
import os
from skimage.feature import graycomatrix, graycoprops
import pandas as pd
from sklearn.discriminant_analysis import StandardScaler
from sklearn.model_selection import LeaveOneGroupOut, StratifiedKFold
from sklearn.metrics import accuracy_score, confusion_matrix, recall_score
import xgboost as xgb
import seaborn as sns
from imblearn.over_sampling import SMOTE
#from tensorflow.keras.applications import EfficientNetB0
#from tensorflow.keras.preprocessing.image import ImageDataGenerator
#from tensorflow.keras.layers import Dense, GlobalAveragePooling2D
#from tensorflow.keras.models import Model
#from tensorflow.keras.optimizers import Adam
#from tensorflow.keras.callbacks import EarlyStopping
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, accuracy_score
from sklearn.model_selection import GroupKFold
from sklearn.metrics import accuracy_score, recall_score, confusion_matrix
import time
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import GroupKFold
from sklearn.metrics import accuracy_score, recall_score, confusion_matrix


#NC = 763994 + 769221 mod 2 = 1  XGBoost
#ND = 763994 + 769221 mod 5 = 0  ResNet50

class ImageApp:
    def __init__(self, master):
        self.master = master
        self.images = [] #fotos dos pacientes
        self.current_image_index = 0 #index da imagem atual do paciente
        self.current_patient_index = 0 #index do paciente atual

        self.zoom_factor = 1.0  #fator de zoom inicial
        self.zoom_increment = 0.2  #quantidade de zoom por clique

        #adiciona botões para zoom in e zoom out
        self.zoom_in_button = tk.Button(master, text="Zoom +", command=self.zoom_in)
        self.zoom_in_button.pack(pady=10)

        self.zoom_out_button = tk.Button(master, text="Zoom -", command=self.zoom_out)
        self.zoom_out_button.pack(pady=10)

        #vincula o clique do mouse à imagem para definir o ponto de zoom

        #variáveis para armazenar o ponto de zoom
        self.zoom_center_x = None
        self.zoom_center_y = None
        
        self.rois = []  #lista para armazenar as ROIs
        self.base_dir = "pacientes"  #diretório base onde as ROIs serão salvas

        self.patient_listbox = Listbox(master, width=30)
        self.patient_listbox.pack(side="left", fill="y", padx=10, pady=10)

        #configuração da barra de rolagem a esquerda
        self.scrollbar = Scrollbar(master)
        self.scrollbar.pack(side="left", fill="y")
        self.patient_listbox.config(yscrollcommand=self.scrollbar.set)
        self.scrollbar.config(command=self.patient_listbox.yview)

        #exibição da imagem à diireita
        self.imageBox = tk.Frame(master, width=600, height=600, bg="lightgray")
        self.imageBox.pack(side="right", fill="both", expand=True, padx=10, pady=10)
        self.placeholder_text = Label(self.imageBox, text="Imagem será exibida aqui", bg="lightgray")
        self.placeholder_text.pack(expand=True)
        self.placeholder_text.bind("<Button-1>", self.set_zoom_center)


        #botões de navegação ao centro
        self.previous_button = tk.Button(master, text="Imagem Anterior", command=self.previous_image)
        self.previous_button.pack(pady=10)
        self.next_button = tk.Button(master, text="Próxima Imagem", command=self.next_image)
        self.next_button.pack(pady=10)

        #botão para carregar o arquivo .mat
        self.load_button = tk.Button(master, text="Carregar Arquivo", command=self.load_mat_file)
        self.load_button.pack(pady=10)

        #botão para calcular e mostrar o histograma
        self.histogram_button = tk.Button(master, text="Mostrar Histograma", command=self.show_histogram)
        self.histogram_button.pack(pady=10)
        
        #botão para Recortar ROI
        self.ROI_button = tk.Button(master, text="Selecionar ROI", command=self.select_ROI)
        self.ROI_button.pack(pady=10)

        #botão para visualizar ROIs salvas
        self.view_rois_button = tk.Button(master, text="Ver ROIs Salvas", command=self.open_roi_view_window)
        self.view_rois_button.pack(pady=10)

        # Botão para executar o classificador
        self.run_classifier_button = tk.Button(
            master,
            text="Executar Classificador Raso",
            command=lambda: self.classify_patients_with_balance('roi_descriptors_data.csv')
        )
        self.run_classifier_button.pack(pady=10)
        
        # Botão para executar o classificador profundo
        self.run_deep_classifier_button = tk.Button(
            master,
            text="Executar Classificador Profundo",
            command=lambda: self.classify_with_efficientnet('roi_descriptors_data.csv')
        )
        self.run_deep_classifier_button.pack(pady=10)

        self.patient_listbox.bind('<<ListboxSelect>>', self.on_patient_select)

    def load_mat_file(self):
        #selecionar o arquivo
        arquivo = filedialog.askopenfilename(title="Selecione uma imagem",
                                              filetypes=[("Arquivos de imagem", "*.png;*.jpg;*.mat")])
        if not arquivo:
            return

        try:
            if arquivo.endswith('.mat'):
                #carregar arquivo .mat
                data = loadmat(arquivo)
                imagens = data['data']

                if 'images' in imagens.dtype.names:
                    imagens_array = imagens['images']
                    self.images = []

                    #criar o diretório base (pacientes) se não existir
                    if not os.path.exists(self.base_dir):
                        os.makedirs(self.base_dir)

                    #carregar imagens e diretorio de roi's de cada paciente 
                    for patient_index, img_array in enumerate(imagens_array[0]):  # Acesse a primeira dimensão do .mat
                        #criar diretorio para cada paciente
                        patient_dir = os.path.join(self.base_dir, f"Paciente_{patient_index + 1:02d}")
                        if not os.path.exists(patient_dir):
                            os.makedirs(patient_dir)

                        patient_images = []
                        for i in range(img_array.shape[0]):  
                            #tranforma a imagem do .mat em um formato exibivel
                            single_img = img_array[i]
                            if isinstance(single_img, np.ndarray):
                                img = Image.fromarray(single_img.astype('uint8'))
                                patient_images.append(img)

                        self.images.append(patient_images)  # Adiciona as imagens do paciente à lista

                    #atualizar a lista de pacientes
                    self.patient_listbox.delete(0, tk.END)
                    for patient_index in range(len(self.images)):
                        self.patient_listbox.insert(tk.END, f"Paciente {patient_index + 1}")

                else:
                    messagebox.showerror("Erro", "A chave 'images' não foi encontrada no array de registros.")
                    return
            else: 
                img = Image.open(arquivo)
                self.images.append([img])

                #criar o diretório base (pacientes) se não existir
                if not os.path.exists(self.base_dir):
                    os.makedirs(self.base_dir)


                self.patient_listbox.delete(0, tk.END)
                for patient_index in range(len(self.images)):
                    self.patient_listbox.insert(tk.END, f"Paciente {patient_index + 1}")
                    
                    #criar diretorio para cada paciente (entende que cada png é de um paciente diferente)
                    patient_dir = os.path.join(self.base_dir, f"Paciente_{patient_index + 1:02d}")
                    if not os.path.exists(patient_dir):
                        os.makedirs(patient_dir)

        except Exception as e:
            messagebox.showerror("Erro", f"Erro ao carregar o arquivo .mat: {str(e)}")

    def on_patient_select(self, event):
        self.zoom_factor = 1.0
        selection = self.patient_listbox.curselection()
        if selection:
            self.current_patient_index = selection[0]  #pega o índice do paciente selecionado
            self.current_image_index = 0  #reiniciar o índice da imagem
            self.show_image()  #exibe a primeira imagem do paciente selecionado
    def set_zoom_center(self, event):
        if self.images and self.current_patient_index < len(self.images):
            img = self.images[self.current_patient_index][self.current_image_index]
            width, height = img.size  # Tamanho real da imagem

            #obter o tamanho da imagem exibida no widget (geralmente redimensionada)
            widget_width = self.placeholder_text.winfo_width()
            widget_height = self.placeholder_text.winfo_height()

            #calcula o fator de escala com base no redimensionamento da imagem
            scale_x = width / widget_width
            scale_y = height / widget_height

            #pega a posição do clique relativa à imagem exibida
            self.zoom_center_x = int(event.x * scale_x)
            self.zoom_center_y = int(event.y * scale_y)

            #aplica o zoom
            self.zoom_in()

    #função para aplicar o zoom in
    def zoom_in(self):
        if self.images and self.current_patient_index < len(self.images):
            self.zoom_factor += self.zoom_increment
            self.show_zoomed_image()

    #função para aplicar o zoom out
    def zoom_out(self):
        if self.images and self.current_patient_index < len(self.images) and self.zoom_factor > 1:
            self.zoom_factor -= self.zoom_increment
            self.show_zoomed_image()
        else:
            self.show_image()

    #função que exibe a imagem com o zoom aplicado
    def show_zoomed_image(self, img=None, widget=None):
        # Se nenhum widget for fornecido, usa o padrão (imagem principal do paciente)
        if widget is None:
            widget = self.placeholder_text

        # Usa a imagem principal do paciente se nenhuma imagem específica for fornecida
        if img is None:
            img = self.images[self.current_patient_index][self.current_image_index]

        width, height = img.size

        # Aplica o zoom centralizado no ponto selecionado, se definido
        if self.zoom_center_x is not None and self.zoom_center_y is not None:
            zoom_width = int(width / self.zoom_factor)
            zoom_height = int(height / self.zoom_factor)

            left = max(self.zoom_center_x - zoom_width // 2, 0)
            top = max(self.zoom_center_y - zoom_height // 2, 0)
            right = min(left + zoom_width, width)
            bottom = min(top + zoom_height, height)
            
            # Recorta a imagem de acordo com o zoom
            img_cropped = img.crop((left, top, right, bottom))
            img_zoomed = img_cropped.resize((width, height), Image.LANCZOS)
            
        else:
            # Sem ponto de zoom centralizado, redimensiona a imagem original
            img_zoomed = img.resize((400, 400), Image.LANCZOS)

        img_tk = ImageTk.PhotoImage(img_zoomed)
        widget.config(image=img_tk)
        widget.image = img_tk  # Manter referência

    def show_image(self):
        if self.images and self.current_patient_index < len(self.images):
            img = self.images[self.current_patient_index][self.current_image_index]
            img.thumbnail((400, 400))  #redimensionar para exibição
            img_tk = ImageTk.PhotoImage(img)
            self.placeholder_text.config(image=img_tk)
            self.placeholder_text.image = img_tk  #manter referência

    #exibe a proxima imagem do paciente manipulando o indice de imagem atual
    def next_image(self):
        if self.images and self.current_patient_index < len(self.images):
            patient_images = self.images[self.current_patient_index]
            if self.current_image_index < len(patient_images) - 1:
                self.current_image_index += 1
                self.zoom_factor = 1.0
                self.show_image()

    #exibe a imagem anterior do paciente manipulando o indice de imagem atual
    def previous_image(self):
        if self.images and self.current_patient_index < len(self.images):
            if self.current_image_index > 0:
                self.current_image_index -= 1
                self.zoom_factor = 1.0
                self.show_image()

    def show_histogram(self):
        if self.images and self.current_patient_index < len(self.images):
            imagem = self.images[self.current_patient_index][self.current_image_index]
            
            # Converter a imagem para tons de cinza
            imagem_gray = imagem.convert('L')
            
            # Obter os dados de pixel da imagem em tons de cinza
            dados = np.array(imagem_gray).flatten()  # Flatten para transformar em uma lista 1D
            
            # Remover os pixels de valor 0 (preto) que representam o fundo
            dados_sem_fundo = dados[dados > 0]  # Manter apenas valores maiores que 0
            
            # Inicializar o histograma com 255 bins (para níveis de 1 a 255, ignorando o 0)
            histograma, bins = np.histogram(dados_sem_fundo, bins=255, range=(1, 255))

            # Definir o limite superior do eixo Y com base na maior frequência do histograma
            max_frequencia = max(histograma)

            # Criar o gráfico do histograma
            plt.figure("Histograma")
            plt.title("Histograma de Tons de Cinza (Sem Fundo Preto)")
            plt.xlabel("Intensidade")
            plt.ylabel("Frequência")
            plt.xlim([1, 255])  # O intervalo agora vai de 1 a 255
            plt.ylim([0, max_frequencia * 1.1])  # Ajustar o eixo Y com 10% de folga acima do valor máximo
            plt.plot(histograma, color='black')  # Plotar o histograma em preto
            plt.grid(axis='y', linestyle='--', alpha=0.7)  # Adicionar grade no eixo y
            plt.show()

    def show_histogramImgPath(self, img_path):
        #exibir o histograma da imagem dada
        image = Image.open(img_path)
        imagem_gray = image.convert('L')
        dados = np.array(imagem_gray).flatten()
        histograma, bins = np.histogram(dados, bins=256, range=[0, 256])
        max_frequencia = histograma.max() 

        #exibir o histograma em uma nova janela ou como preferir
        plt.figure()
        plt.title(f'Histograma da Imagem: {img_path}')
        plt.xlabel('Intensidade')
        plt.ylabel('Frequência')
        plt.xlim([0, 255])  # O intervalo agora vai de 1 a 255
        plt.ylim([0, max_frequencia * 1.1])  # Ajustar o eixo Y com 10% de folga acima do valor máximo
        plt.plot(histograma, color='black')  # Plotar o histograma em preto
        plt.grid(axis='y', linestyle='--', alpha=0.7)  # Adicionar grade no eixo y
        plt.show()                          
        
    def open_roi_view_window(self):
        roi_window = Toplevel(self.master)
        roi_window.title("Visualizar ROIs Salvas")
        roi_window.geometry("800x600")

        # Lista de pacientes
        patient_list_frame = Frame(roi_window)
        patient_list_frame.pack(side="left", fill="y", padx=10, pady=10)

        patient_listbox = Listbox(patient_list_frame, width=30)
        patient_listbox.pack(side="left", fill="y")

        scrollbar = Scrollbar(patient_list_frame, orient="vertical")
        scrollbar.config(command=patient_listbox.yview)
        patient_listbox.config(yscrollcommand=scrollbar.set)
        scrollbar.pack(side="right", fill="y")

        # Container para a área de ROIs (adicionando o Scrollbar)
        roi_display_frame = Frame(roi_window)
        roi_display_frame.pack(side="right", fill="both", expand=True, padx=10, pady=10)

        canvas = Canvas(roi_display_frame)
        canvas.pack(side="left", fill="both", expand=True)

        scrollbar_rois = Scrollbar(roi_display_frame, orient="vertical", command=canvas.yview)
        scrollbar_rois.pack(side="right", fill="y")

        canvas.configure(yscrollcommand=scrollbar_rois.set)
        canvas.bind("<Configure>", lambda e: canvas.configure(scrollregion=canvas.bbox("all")))

        roi_inner_frame = Frame(canvas)
        canvas.create_window((0, 0), window=roi_inner_frame, anchor="nw")

        # Preencher a lista de pacientes
        for patient_index in range(len(self.images)):
            patient_listbox.insert(tk.END, f"Paciente {patient_index + 1}")

        def on_patient_select(event):
            selection = patient_listbox.curselection()
            if selection:
                patient_index = selection[0]
                self.display_patient_rois(patient_index, roi_inner_frame)

        patient_listbox.bind('<<ListboxSelect>>', on_patient_select)
        

    # Selecionar a ROI do fígado e rim
    def select_ROI(self):
        if self.images and self.current_patient_index < len(self.images):
            
            imagem_original = self.images[self.current_patient_index][self.current_image_index].convert("L")
            original_width, original_height = imagem_original.size

            # Redimensionar 
            imagem = imagem_original.copy()
            imagem.thumbnail((400, 400))  
            scaled_width, scaled_height = imagem.size
            scale_x = original_width / scaled_width
            scale_y = original_height / scaled_height

            rois = []
            roi_liver_coords = None  # Armazenar as coordenadas do fígado

            def onselect(eclick, erelease):
                # Coordenadas do clique inicial
                x1, y1 = int(eclick.xdata), int(eclick.ydata)

                # Definir as coordenadas finais fixas para 28x28 pixels
                x2 = x1 + 28
                y2 = y1 + 28

                x1_original = int(x1 * scale_x)
                y1_original = int(y1 * scale_y)
                x2_original = int(x2 * scale_x)
                y2_original = int(y2 * scale_y)

                # Recortar a ROI 
                roi = imagem_original.crop((x1_original, y1_original, x2_original, y2_original))
                
                rois.append(roi)

                if len(rois) == 1:
                    # Armazena as coordenadas da primeira ROI para o fígado
                    nonlocal roi_liver_coords
                    roi_liver_coords = (x1, y1)

                    # Desenhar quadrado verde ao redor da ROI 
                    ax.add_patch(plt.Rectangle((roi_liver_coords[0], roi_liver_coords[1]), 28, 28,
                                               edgecolor='green', facecolor='none', lw=2))
                    fig.canvas.draw() 

                    messagebox.showinfo("Seleção de ROI", "Selecione agora uma imagem do rim.")
                elif len(rois) == 2:
                    # Obter as ROIs do fígado e rim
                    roi_kidney_coords = (x1, y1)

                    roi_liver = rois[0]
                    roi_kidney = rois[1]

                    # Calcular as médias de tons de cinza
                    liver_mean = self.calculate_gray_mean(roi_liver)
                    kidney_mean = self.calculate_gray_mean(roi_kidney)

                    hi = self.calculate_HI(liver_mean, kidney_mean)

                    # Ajustar os tons de cinza da ROI 
                    roi_liver_adjusted = self.adjust_liver_roi(roi_liver, hi)

                    # Salvar a ROI 
                    patient_number = f"{self.current_patient_index + 1:02d}"
                    image_number = f"{self.current_image_index}"
                    roi_filename_liver = f"ROI_{patient_number}_{image_number}.png"

                    patient_dir = os.path.join(self.base_dir, f"Paciente_{patient_number}")
                    os.makedirs(patient_dir, exist_ok=True)
                    roi_liver_adjusted_path = os.path.join(patient_dir, roi_filename_liver)
                    roi_liver_adjusted.save(roi_liver_adjusted_path)
        
                    glcm_descriptors, tamura_descriptors = self.show_glcm_descriptors(roi_liver_adjusted_path ,False)
                    # Coloca no csv
                    self.save_to_csv_descriptors(roi_filename_liver, patient_number, hi, {**glcm_descriptors, **tamura_descriptors})
                    self.save_to_csv_rois(roi_filename_liver, patient_number, hi, roi_liver_coords, roi_kidney_coords)
                    messagebox.showinfo("Sucesso", f"ROI do fígado ajustada e salva como {roi_filename_liver}")

                    # Fechar a janela após salvar a ROI do fígado ajustada
                    plt.close()

            # Usar RectangleSelector para permitir ao usuário selecionar a ROI
            fig, ax = plt.subplots()
            ax.imshow(imagem, cmap="gray")  # Exibir a imagem em tons de cinza

            messagebox.showinfo("Seleção de ROI", "Selecione primeiro uma imagem do fígado.")

            roi_selector = RectangleSelector(ax, onselect, useblit=True, button=[1], interactive=True)

            def onmove(event):
                if event.xdata is not None and event.ydata is not None:
                    roi_selector.extents = (event.xdata, event.xdata + 28, event.ydata, event.ydata + 28)
                    roi_selector.update()

            fig.canvas.mpl_connect('motion_notify_event', onmove)
            plt.show()

    # Exibe as ROIs salvas de um paciente
    def display_patient_rois(self, patient_index, parent_frame):
        # Limpa o frame anterior
        for widget in parent_frame.winfo_children():
            widget.destroy()

        patient_dir = os.path.join(self.base_dir, f"Paciente_{patient_index + 1:02d}")

        # Verifica se o diretório do paciente existe
        if os.path.exists(patient_dir):
            roi_files = [f for f in os.listdir(patient_dir) if f.startswith("ROI_") and f.endswith(".png")]

            # Se não houver ROIs no diretório, exibe uma mensagem de erro
            if not roi_files:
                error_label = Label(parent_frame, text="Nenhuma ROI encontrada para este paciente.", fg="red")
                error_label.pack(pady=10)
                return

            # Exibe cada ROI 
            for roi_file in roi_files:
                roi_item_frame = Frame(parent_frame)
                roi_item_frame.pack(fill="x", padx=10, pady=5)

                img_path = os.path.join(patient_dir, roi_file)
                
                roi_image = Image.open(img_path)
                roi_image = roi_image.resize((100, 100))  # Amplia para exibição
    
                img_tk = ImageTk.PhotoImage(roi_image)
                img_label = Label(roi_item_frame, image=img_tk)
                img_label.image = img_tk  # Manter a referência da imagem
                img_label.pack(side="left")

                roi_label = Label(roi_item_frame, text=f"Paciente {patient_index + 1}, Imagem {roi_file.split('_')[2]}")
                roi_label.pack(side="left", padx=10)

                # Botões de zoom in e zoom out
                zoom_in_button = Button(roi_item_frame, text="Zoom In", command=lambda img=img_path, label=img_label: self.zoom_in_roi(img, label))
                zoom_in_button.pack(side="left", padx=5)

                zoom_out_button = Button(roi_item_frame, text="Zoom Out", command=lambda img=img_path, label=img_label: self.zoom_out_roi(img, label))
                zoom_out_button.pack(side="left", padx=5)

                hist_button = Button(roi_item_frame, text="Ver Histograma", command=lambda img_path=img_path: self.show_histogramImgPath(img_path))
                hist_button.pack(side="left", padx=10)

                glcm_button = Button(roi_item_frame, text="Mostrar GLCM e Descritores", command=lambda img_path=img_path: self.show_glcm_descriptors(img_path, True))
                glcm_button.pack(side="left", padx=10)

        else:
            # Diretório não encontrado
            error_label = Label(parent_frame, text="Diretório do paciente não encontrado.", fg="red")
            error_label.pack(pady=10)
            
    # Calcula  GLCM
    def calculate_glcm_descriptors(self, image, distances):
                descriptors = {'Homogeneity': [], 'Entropy': []}
                angles = [0, np.pi/4, np.pi/2, 3*np.pi/4]
    
                # Calcular GLCM com múltiplas distâncias e ângulos
                glcm = graycomatrix(image, distances=distances, angles=angles, symmetric=True, normed=True)
    
                # Calcular homogeneidade e entropia para cada distância e ângulo
                for i, dist in enumerate(distances):
                    homogeneity_values = []
                    entropy_values = []
                    for j, angle in enumerate(angles):
                        homogeneity = graycoprops(glcm, 'homogeneity')[i, j]
                        homogeneity_values.append(homogeneity)
    
                        # Calcular entropia para GLCM normalizada do ângulo
                        glcm_normalized = glcm[:, :, i, j] / np.sum(glcm[:, :, i, j])  # Normalizar
                        entropy = -np.sum(glcm_normalized * np.log2(glcm_normalized + 1e-10))
                        entropy_values.append(entropy)
    
                    descriptors['Homogeneity'].append(homogeneity_values)
                    descriptors['Entropy'].append(entropy_values)
    
                return descriptors

    # Calcula os descritores de Tamura
    def calculate_tamura_descriptors(self, image):
        descriptors = {}

        descriptors['Coarseness'] = np.var(image)

        descriptors['Contrast'] = np.std(image)

        gx = cv2.Sobel(image, cv2.CV_64F, 1, 0, ksize=5)
        gy = cv2.Sobel(image, cv2.CV_64F, 0, 1, ksize=5)
        gradient_magnitude = np.sqrt(gx**2 + gy**2)
        descriptors['Directionality'] = np.mean(gradient_magnitude)

        line_kernel = np.array([[-1, -1, -1], [2, 2, 2], [-1, -1, -1]])
        line_likeness = cv2.filter2D(image.astype(float), -1, line_kernel)
        descriptors['Line-likeness'] = np.mean(line_likeness)

        descriptors['Regularity'] = np.std(image) / (np.mean(image) + 1e-10)

        descriptors['Roughness'] = 1 / (np.var(image) + 1e-10)

        return descriptors

    # Calcula GLCM e Tamura Descritores e exibe em uma janela
    def show_glcm_descriptors(self, image_path, showWindow):
        distances = [1, 2, 4, 8]
        angles = [0, np.pi/4, np.pi/2, 3*np.pi/4]
        imagem = Image.open(image_path)
        imagem_gray = np.array(imagem.convert('L'))  
    
        glcm_descriptors = self.calculate_glcm_descriptors(imagem_gray, distances)
        tamura_descriptors = self.calculate_tamura_descriptors(imagem_gray)
        
        # Fazer janela
        if showWindow:
            root = tk.Tk()
            root.title("GLCM e Tamura Descritores")
    
            frame = ttk.Frame(root, padding="10")
            frame.grid(row=0, column=0, sticky=(tk.W, tk.E, tk.N, tk.S))
            frame.columnconfigure(0, weight=1)
            frame.rowconfigure(0, weight=1)
    
            # Descritores GLCM
            glcm_label = ttk.Label(frame, text="GLCM Descritores", font=("Helvetica", 12, "bold"))
            glcm_label.grid(row=0, column=0, sticky=tk.W, pady=5)
    
            row_num = 1
            for name, values in glcm_descriptors.items():
                for i, dist_values in enumerate(values):
                    for j, angle_value in enumerate(dist_values):
                        angle_deg = int(np.degrees(angles[j]))
                        ttk.Label(frame, text=f"{name} (distância {distances[i]}, ângulo {angle_deg}°): {angle_value:.4f}").grid(row=row_num, column=0, sticky=tk.W)
                        row_num += 1
    
            # Descritores de Tamura
            tamura_label = ttk.Label(frame, text="Tamura Descritores", font=("Helvetica", 12, "bold"))
            tamura_label.grid(row=0, column=1, sticky=tk.W, pady=5)
    
            row_num = 1  # Reiniciar a contagem de linhas para a segunda coluna
            for name, value in tamura_descriptors.items():
                ttk.Label(frame, text=f"{name}: {value:.4f}").grid(row=row_num, column=1, sticky=tk.W)
                row_num += 1
    
            root.mainloop()
        return glcm_descriptors, tamura_descriptors

    # Calcula a média de tons de cinza de uma ROI
    def calculate_gray_mean(self, roi):
        roi_gray = roi.convert('L')
        pixels = list(roi_gray.getdata())
        return sum(pixels) / len(pixels)

    # Calcula o índice hepatorenal (HI) de uma ROI
    def calculate_HI(self, liver_mean, kidney_mean):
        return liver_mean / kidney_mean

    # Ajusta os tons de cinza de uma ROI do fígado usando o HI
    def adjust_liver_roi(self, roi_liver, hi):
        roi_liver_gray = roi_liver.convert('L')
        liver_pixels = list(roi_liver_gray.getdata())

        # Ajustar os tons de cinza usando o HI
        liver_adjusted = [(int(p * hi)) for p in liver_pixels]

        # Garantir que os valores estejam no intervalo [0, 255]
        liver_adjusted = [min(max(p, 0), 255) for p in liver_adjusted]

        # Criar nova imagem ajustada
        roi_liver_adjusted = roi_liver_gray.copy()
        roi_liver_adjusted.putdata(liver_adjusted)

        return roi_liver_adjusted
    
    #zooms nas rois
    def zoom_in_roi(self, img_path, img_label):
        self.zoom_factor += self.zoom_increment
        self.show_zoomed_roi(img_path, img_label)
        
    #zooms out nas rois
    def zoom_out_roi(self, img_path, img_label):
        if self.zoom_factor > 1.0:
            self.zoom_factor -= self.zoom_increment
        self.show_zoomed_roi(img_path, img_label)

    def show_zoomed_roi(self, img_path, img_label):
        roi_image = Image.open(img_path)
        zoomed_size = (int(100 * self.zoom_factor), int(100 * self.zoom_factor))
        roi_image = roi_image.resize(zoomed_size)

        img_tk = ImageTk.PhotoImage(roi_image)
        img_label.config(image=img_tk)
        img_label.image = img_tk  # Mantém a referência da imagem redimensionada

    def save_to_csv_descriptors(self, roi_filename, patient_number, hi, descriptors):
        if int(patient_number) > 16:
            patient_class = "Esteatose"
        else: 
            patient_class = "Healthy"
        
        csv_filename = "roi_descriptors_data.csv"  # Nome do arquivo CSV

        # Verifica se o arquivo já existe; se não, cria e adiciona cabeçalho
        file_exists = os.path.isfile(csv_filename)
        with open(csv_filename, mode='a', newline='') as file:
            writer = csv.writer(file)
            # Cabeçalhos
            if not file_exists:
                writer.writerow(["Nome do Arquivo", "Classe", "HI", "Homogeneity", "Entropy", "Coarseness", "Contrast", "Directionality", "Line-likeness", "Regularity", "Roughness"])

            # Converte os arrays em strings com valores reais, considerando distâncias e ângulos
            homogeneity_str = ", ".join([
                f"{float(value):.4f}"
                for dist_values in descriptors["Homogeneity"]
                for value in dist_values
            ])

            entropy_str = ", ".join([
                f"{float(value):.4f}"
                for dist_values in descriptors["Entropy"]
                for value in dist_values
            ])


            # Adiciona os dados
            writer.writerow([
                roi_filename,
                patient_class,
                hi,
                homogeneity_str,
                entropy_str,
                descriptors["Coarseness"],
                descriptors["Contrast"],
                descriptors["Directionality"],
                descriptors["Line-likeness"],
                descriptors["Regularity"],
                descriptors["Roughness"]
            ])

    def save_to_csv_rois(self, roi_filename, patient_number, hi, roi_liver_coords, roi_kidney_coords):
        if int(patient_number) > 16:
            patient_class = "Esteatose"
        else: 
            patient_class = "Healthy"

        csv_filename = "roi_data.csv"  # Nome do arquivo CSV

        # Verifica se o arquivo já existe; se não, cria e adiciona cabeçalho
        file_exists = os.path.isfile(csv_filename)
        with open(csv_filename, mode='a', newline='') as file:
            writer = csv.writer(file)

            # Cabeçalhos
            if not file_exists:
                writer.writerow(["Nome do Arquivo", "Classe", "HI", "roi_liver_coords", "roi_kidney_coords"])

            # Adiciona os dados
            writer.writerow([
                roi_filename,
                patient_class,
                hi,
                roi_liver_coords,
                roi_kidney_coords,
            ])
    def classify_patients_with_balance(self, csv_path):
        data = pd.read_csv(csv_path)

        # Transformar saudaveis em 0 e doentes em 1
        data['Classe'] = data['Classe'].map({'Healthy': 0, 'Esteatose': 1})

        # Normalizar os campos que são 'arrays' de floats (separados por ,)
        def process_column(column):
            return column.apply(lambda x: np.mean([float(i) for i in str(x).split(',')]))

        data['Homogeneity'] = process_column(data['Homogeneity'])
        data['Entropy'] = process_column(data['Entropy'])
      
        # Processar outras colunas, se necessário
        for col in ["Coarseness", "Contrast", "Directionality", 
                    "Line-likeness", "Regularity", "Roughness"]:
            
            data[col] = data[col].astype(float)  # Certifique-se de que os valores sejam numéricos

        # Features e rótulos
        colunas = ["Homogeneity", "Entropy", "Coarseness", "Contrast", 
                           "Directionality", "Line-likeness", "Regularity", "Roughness"]
        caracteristicas = data[colunas].values
        classe = data["Classe"].values

        # Configurar validação cruzada estratificada
        skf = StratifiedKFold(n_splits=55, shuffle=True, random_state=77)

        # Inicializar listas para métricas
        acuracias = []
        sensibilidades = []
        especificidades = []
        matrizes_confusao = []

        # Calcular scale_pos_weight para XGBoost (numero da classe minoritaria / classe maioritaria)
        count_healthy = len(classe[classe == 0])
        count_esteatose = len(classe[classe == 1])
        scale_pos_weight = count_healthy / count_esteatose

        for train_index, test_index in skf.split(caracteristicas, classe):
            caracteristicas_treino, caracteristicas_teste = caracteristicas[train_index], caracteristicas[test_index]
            classe_train, classe_test = classe[train_index], classe[test_index]

            # Modelo XGBoost com scale_pos_weight
            model = xgb.XGBClassifier(eval_metric="logloss", 
                                      scale_pos_weight=scale_pos_weight)
            model.fit(caracteristicas_treino, classe_train)

            classe_predita = model.predict(caracteristicas_teste)

            matriz_confusao = confusion_matrix(classe_test, classe_predita)
            matrizes_confusao.append(matriz_confusao)

            acuracia = accuracy_score(classe_test, classe_predita)
            sensibilidade = recall_score(classe_test, classe_predita)  
            especificidade = matriz_confusao[0, 0] / (matriz_confusao[0, 0] + matriz_confusao[0, 1]) if (matriz_confusao[0, 0] + matriz_confusao[0, 1]) > 0 else 0 
            acuracias.append(acuracia)
            sensibilidades.append(sensibilidade)
            especificidades.append(especificidade)

        media_acuracia = np.mean(acuracias)
        media_sensibilidade = np.mean(sensibilidades)
        media_especificidade = np.mean(especificidades)

        fig, ax = plt.subplots(1, 2, figsize=(14, 6))
        
        ax[0].bar(['Acurácia', 'Sensibilidade', 'Especificidade'], 
                  [media_acuracia, media_sensibilidade, media_especificidade], color=['blue', 'green', 'red'])
        ax[0].set_ylim(0, 1)
        ax[0].set_title('Métricas Médias')
        ax[0].set_ylabel('Valor')
        
        for i, v in enumerate([media_acuracia, media_sensibilidade, media_especificidade]):
            ax[0].text(i, v + 0.02, f"{v:.2f}", ha='center')

        combined_conf_matrix = np.sum(matrizes_confusao, axis=0)
        sns.heatmap(combined_conf_matrix, annot=True, fmt='d', cmap='Blues', ax=ax[1])
        ax[1].set_title("Matriz de Confusão Combinada")
        ax[1].set_xlabel("Predito")
        ax[1].set_ylabel("Verdadeiro")
        
        plt.tight_layout()
        plt.show()

# Main
def main():
    root = tk.Tk()
    root.title("Trabalho 1 - Processamento de Imagens")
    root.geometry("800x600")

    app = ImageApp(root)

    root.mainloop()

if __name__ == "__main__":
    main()
