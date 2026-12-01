import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os
from pathlib import Path

st.set_page_config(
    page_title='Minerals Identification EDA',
    layout='wide',
    initial_sidebar_state='expanded'
)

dataset =  'https://drive.google.com/drive/folders/18ly9vDnYqlMgEwSUredTySFCL2zoXwpr?usp=drive_link'

def run():
    st.title('Minerals Identification Data Analysis')

    st.subheader('Created by: Putri')

    st.image('https://media.istockphoto.com/id/184119870/photo/amethyst-crystals.jpg?s=612x612&w=0&k=20&c=Wg_hsjXsmLqn0By-rF1SVyDIj7INBKfzjyuJOwMjPGc=',
             caption='Purple Quartz - Amethyst, due to natural radioactives containing')

    st.markdown('Mineral identification is a basic skill in geological studies,')
    st.markdown(' aims to characterize rocks properties and tracing diagenesis and mineralization ')
    st.markdown('process. Traditional methods of observation under microscope are subject to')
    st.markdown('many complex factors, such as the limitations of resolution and magnification,')
    st.markdown('so they are poor in qualitative analysis and inefficient. With expansion of')
    st.markdown('geological prospectives, it is necessary to provide information for all minerals and trace elements in rocks.')
    st.markdown("Therefore this project aims to automate classification of mineral's optic features using Convolutional Neural Network(CNN).")
    st.markdown(' ')
    st.markdown('Wei, Lou, et al. 2020. *Review of Mineral Recognition and Its Future*. Elsevier: Applied Geochemistry Vol.122.')
    st.markdown('-'*40)

    with st.write('**View the Data**')
    fig=plt.figure(figsize=(16,8))
    image_extension = ('.jpg', '.jpeg', '.gif', '.png')
    counts ={}
    folders = os.listdir(dataset)
    for folder in folders:
        folder_path = os.path.join(dataset, folder)
        if os.path.isdir(folder_path):
            counts[folder] = len([
                f for f in os.listdir(folder_path)
                if f.lower().endswith(image_extension)
            ])

    df_counts = pd.DataFrame(list(counts.items()), columns =['labels', 'total_image_files'])
    df_counts = df_counts.sort_values('labels', ascending=True).reset_index(drop=True)
    print(df_counts)
    print('\n Total Image Files: ', df_counts['total_image_files'].sum())
    # viz total image files within dataset
    plt.figure(figsize=(10,8))
    sns.histplot(data=df_counts,
                x='labels',
                weights='total_image_files')
    plt.title('Total Minerals per Class')
    plt.xlabel('Label')
    plt.ylabel('Total image files')
    plt.tight_layout()
    plt.show()

if __name__ == '__main__':
    run()
    