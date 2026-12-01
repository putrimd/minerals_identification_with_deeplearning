import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from google.oauth2 import service_account
from google.auth.transport.requests import AuthorizedSession

st.set_page_config(
    page_title='Minerals Identification EDA',
    layout='wide',
    initial_sidebar_state='expanded'
)

FOLDER_ID = '18ly9vDnYqlMgEwSUredTySFCL2zoXwpr'   # folder yang langsung berisi 7 folder kelas
DRIVE_API = 'https://www.googleapis.com/drive/v3/files'
FOLDER_MIME = 'application/vnd.google-apps.folder'


def get_session():
    creds = service_account.Credentials.from_service_account_info(
        dict(st.secrets['gcp_service_account']),
        scopes=['https://www.googleapis.com/auth/drive.readonly'],
    )
    return AuthorizedSession(creds)


def list_children(parent_id, session):
    """Ambil semua isi satu folder Drive (dengan paging)."""
    items, page_token = [], None
    while True:
        params = {
            'q': f"'{parent_id}' in parents and trashed = false",
            'fields': 'nextPageToken, files(id, name, mimeType)',
            'pageSize': 1000,
        }
        if page_token:
            params['pageToken'] = page_token
        r = session.get(DRIVE_API, params=params, timeout=30)
        r.raise_for_status()
        data = r.json()
        items.extend(data['files'])
        page_token = data.get('nextPageToken')
        if not page_token:
            return items


@st.cache_data(ttl=3600)
def load_counts():
    session = get_session()
    counts = {}
    for item in list_children(FOLDER_ID, session):
        if item['mimeType'] == FOLDER_MIME:
            files = list_children(item['id'], session)
            counts[item['name']] = sum(
                1 for f in files if f['mimeType'].startswith('image/')
            )
    df = pd.DataFrame(list(counts.items()), columns=['labels', 'total_image_files'])
    return df.sort_values('labels').reset_index(drop=True)


def run():
    st.title('Minerals Identification Data Analysis')

    st.subheader('Created by: Putri')

    st.image(
        'https://media.istockphoto.com/id/184119870/photo/amethyst-crystals.jpg?s=612x612&w=0&k=20&c=Wg_hsjXsmLqn0By-rF1SVyDIj7INBKfzjyuJOwMjPGc=',
        caption='Purple Quartz - Amethyst, due to natural radioactives containing'
    )

    st.markdown(
        'Mineral identification is a basic skill in geological studies, '
        'aims to characterize rocks properties and tracing diagenesis and mineralization '
        'process. Traditional methods of observation under microscope are subject to '
        'many complex factors, such as the limitations of resolution and magnification, '
        'so they are poor in qualitative analysis and inefficient. With expansion of '
        'geological prospectives, it is necessary to provide information for all minerals '
        'and trace elements in rocks.'
    )
    st.markdown(
        "Therefore this project aims to automate classification of mineral's optic "
        'features using Convolutional Neural Network (CNN).'
    )
    st.markdown(
        'Wei, Lou, et al. 2020. *Review of Mineral Recognition and Its Future*. '
        'Elsevier: Applied Geochemistry Vol.122.'
    )
    st.markdown('---')

    st.write('**View the Data**')

    if st.button('Refresh data dari Drive'):
        load_counts.clear()

    try:
        df_counts = load_counts()
    except Exception as e:
        st.error(f'Gagal membaca dataset dari Google Drive: {e}')
        st.stop()

    col1, col2 = st.columns([1, 2])

    with col1:
        st.dataframe(df_counts, use_container_width=True, hide_index=True)
        st.metric('Total Image Files', int(df_counts['total_image_files'].sum()))

    with col2:
        fig, ax = plt.subplots(figsize=(10, 6))
        sns.barplot(data=df_counts, x='labels', y='total_image_files', ax=ax)
        ax.set_title('Total Minerals per Class')
        ax.set_xlabel('Label')
        ax.set_ylabel('Total image files')
        plt.setp(ax.get_xticklabels(), rotation=45, ha='right')
        fig.tight_layout()
        st.pyplot(fig)


if __name__ == '__main__':
    run()
