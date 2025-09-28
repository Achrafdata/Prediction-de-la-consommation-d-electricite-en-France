import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import io
import plotly.express as px
import joblib
from   joblib import load
import json
import plotly.graph_objects as go
import folium
from streamlit_folium import folium_static
from folium.plugins import MarkerCluster
from plotly.subplots import make_subplots

df=pd.read_csv("df_final.csv")

# avec wide on force stremlit à afficher les pages en mode large 
st.set_page_config(layout="wide")

st.title("PRÉDICTION DE CONSOMMATION D'ÉNERGIE")





st.sidebar.title("Sommaire")
pages = ["Exploration", "DataVizualization","Cartographie", "Population","Secteur d’activité","Température","Modélisation", "Comparaison des modèles","Prédiction consommation","Prédiction avec température","Modèles avec 10% vs 50% des données","Conclusion"]
page = st.sidebar.radio("Aller vers", pages)

st.sidebar.title("Réalisé par :")
st.sidebar.markdown("""- KALAKHY Achraf  
- GOK Fatih  
- BERNIER Ariel  
- TARLAY Sylvain""")


###----------------------------- PAGE 0 -----------------------------------------###
if page == pages[0]:
    import pandas as pd
    import streamlit as st
    import seaborn as sns
    import matplotlib.pyplot as plt
    import io
    from PIL import Image
    # 🔹 Introduction
    st.markdown("""
    ### Introduction :

    Dans un contexte de transition énergétique, la prédiction de la consommation d’énergie constitue un enjeu stratégique pour optimiser la production, équilibrer l’offre et la demande, et favoriser l’intégration des énergies renouvelables. En France, la demande énergétique est influencée par de nombreux facteurs tels que les conditions météorologiques, l’activité économique ou encore les politiques publiques. Ce projet a pour objectif de modéliser et prédire la consommation d’énergie à partir des données fournies par RTE, enrichies par des informations météorologiques, démographiques et industrielles.

    Afin de rendre ces analyses accessibles et interactives, l’outil Streamlit est utilisé pour développer une application web permettant de visualiser les données, comparer différents modèles de prédiction, et évaluer leur performance. L'approche repose sur l’utilisation de techniques avancées de modélisation, notamment l’apprentissage automatique, afin de proposer des prévisions fiables à court, moyen et long terme.

    **Données sources** : [ODRE - eco2mix](https://opendata.reseaux-energies.fr/explore/dataset/eco2mix-regional-cons-def/information/?disjunctive.libelle_region&disjunctive.nature&sort=-date_heure)
    """)

    # 🔹 Chargement des deux DataFrames
    df_0 = pd.read_csv("eco2mix-regional-cons-def.csv")  # Pour heatmap
    df = pd.read_csv("df_final.csv")  # Pour stats, extrait, structure

    # --------------------------
    # 🔹 HEATMAP sur df_0
    # --------------------------
    st.subheader("📊 Heatmap des valeurs manquantes")
    image = Image.open("heatmap.png")
    st.image(image, caption="Identification des valeurs manquantes, anomalies sur types de variables et doublons", use_container_width=True)
    

    # --------------------------
    # 🔹 INFOS sur df_final
    # --------------------------
    st.subheader("📏 Taille du DataFrame")
    nb_lignes = f"{df.shape[0]:,}".replace(",", " ")
    nb_colonnes = df.shape[1]
    st.write(f"{nb_lignes} lignes x {nb_colonnes} colonnes")

    st.subheader("📋 Structure du DataFrame")
    df_info = pd.DataFrame({
        "N° colonne": range(len(df.columns)),
        "Nom de la colonne": df.columns,
        "Type": df.dtypes.astype(str).values
    })
    st.dataframe(df_info)

    st.subheader("📋 Extrait du DataFrame")
    st.dataframe(df.head(10))

    st.subheader("📈 Statistiques descriptives")
    st.dataframe(df.describe())

    if st.checkbox("Afficher les valeurs manquantes"):
        st.dataframe(df.isna().sum())



###----------------------------- PAGE 1 -----------------------------------------###
if page == pages[1]:
    import pandas as pd
    import plotly.express as px
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots
    import streamlit as st

    st.title("📊 Visualisation de données énergétiques")

    # ➤ Préparation des données
    df.rename(columns={"Date - Heure": "Date"}, inplace=True)
    df["Date"] = pd.to_datetime(df["Date"])
    df = df[df["Date"].dt.year >= 2013]
    df["année"] = df["Date"].dt.year
    df["Energie (TWh)"] = (df["Consommation (MW)"] * 0.5) / 100_0000

    # ➤ Choix de visualisation
    option = st.selectbox(
        "Choisissez une visualisation :",
        [
            "Consommation annuelle",
            "Consommation mensuelle",
            "Répartition de la consommation par région",
            "Évolution production vs consommation",
            "Répartition production par filière"
        ]
    )

    if option == "Consommation annuelle":
        st.subheader("Consommation annuelle d'électricité (en TWh)")
        conso_annuelle = df.groupby("année")["Energie (TWh)"].sum().reset_index()
        conso_annuelle["Energie (TWh)"] = conso_annuelle["Energie (TWh)"].round(2)
        conso_annuelle["label"] = conso_annuelle["Energie (TWh)"].apply(lambda x: f"{x:,.2f}".replace(",", " "))

        fig = px.bar(
            conso_annuelle,
            x="année",
            y="Energie (TWh)",
            text="label",
            title="Consommation annuelle d'électricité (2013 - 2023)",
            color="Energie (TWh)",
            color_continuous_scale="Blues"
        )
        fig.update_traces(textposition="outside")
        fig.update_layout(xaxis_title="Année", yaxis_title="Consommation (TWh)", height=500)
        st.plotly_chart(fig, use_container_width=True)

    elif option == "Consommation mensuelle":
        st.subheader("Consommation mensuelle par année (en TWh)")
        annee_selection = st.slider("Choisissez une année :", int(df["année"].min()), int(df["année"].max()))
        df_annee = df[df["année"] == annee_selection].copy()
        df_annee["mois"] = df_annee["Date"].dt.month

        mois_labels = {
            1: "Janvier", 2: "Février", 3: "Mars", 4: "Avril", 5: "Mai", 6: "Juin",
            7: "Juillet", 8: "Août", 9: "Septembre", 10: "Octobre", 11: "Novembre", 12: "Décembre"
        }

        conso_mensuelle = df_annee.groupby("mois")["Energie (TWh)"].sum().reset_index()
        conso_mensuelle["Energie (TWh)"] = conso_mensuelle["Energie (TWh)"].round(2)
        conso_mensuelle["mois_nom"] = conso_mensuelle["mois"].map(mois_labels)
        conso_mensuelle["label"] = conso_mensuelle["Energie (TWh)"].apply(lambda x: f"{x:,.2f}".replace(",", " "))

        fig2 = px.line(
            conso_mensuelle,
            x="mois_nom",
            y="Energie (TWh)",
            markers=True,
            text="label",
            title=f"Consommation mensuelle en {annee_selection}"
        )
        fig2.update_traces(textposition="top center")
        fig2.update_layout(xaxis_title="Mois", yaxis_title="Consommation (TWh)", height=500)
        st.plotly_chart(fig2, use_container_width=True)

    elif option == "Répartition de la consommation par région":
        st.subheader("Répartition de la consommation par région (en TWh)")
        annee_selection = st.selectbox("Choisissez une année :", sorted(df["année"].unique(), reverse=True))
        df_annee = df[df["année"] == annee_selection]
        conso_region = df_annee.groupby("Région")["Energie (TWh)"].sum().reset_index()
        conso_region = conso_region.sort_values(by="Energie (TWh)", ascending=False)
        conso_region["Energie (TWh)"] = conso_region["Energie (TWh)"].round(2)
        conso_region["label"] = conso_region["Energie (TWh)"].apply(lambda x: f"{x:,.2f}".replace(",", " "))

        fig3 = px.bar(
            conso_region,
            x="Région",
            y="Energie (TWh)",
            text="label",
            title=f"Consommation énergétique par région en {annee_selection} (ordre décroissant)",
            color="Energie (TWh)",
            color_continuous_scale="Blues"
        )
        fig3.update_traces(textposition="outside")
        fig3.update_layout(xaxis_title="Région", yaxis_title="Consommation (TWh)", height=600)
        st.plotly_chart(fig3, use_container_width=True)

    elif option == "Évolution production vs consommation":
        st.subheader("⚡ Évolution de la production et de la consommation électrique")

        colonnes_filieres = [
            "Thermique (MW)", "Nucléaire (MW)", "Eolien (MW)",
            "Solaire (MW)", "Hydraulique (MW)", "Bioénergies (MW)"
        ]

        annees = sorted(df["Date"].dt.year.unique())
        regions = ["France"] + sorted(df["Région"].dropna().unique())
        col1, col2 = st.columns(2)
        with col1:
            annee_selection = st.selectbox("Sélectionnez une année :", annees, key="prod_vs_conso_annee")
        with col2:
            region_selection = st.selectbox("Sélectionnez une région :", regions, key="prod_vs_conso_region")

        # ➤ Filtrage de l'année
        df_filtre = df[df["Date"].dt.year == annee_selection].copy()

        # ➤ Agrégation France ou filtrage régional
        if region_selection == "France":
            df_filtre = df_filtre.groupby("Date").agg({
                "Consommation (MW)": "sum",
                **{col: "sum" for col in colonnes_filieres}
            }).reset_index()
        else:
            df_filtre = df_filtre[df_filtre["Région"] == region_selection]

        # ➤ Calcul production totale
        df_filtre["Production (MW)"] = df_filtre[colonnes_filieres].sum(axis=1)

        # ➤ Affichage du graphique
        fig4 = make_subplots(specs=[[{"secondary_y": True}]])
        fig4.add_trace(
            go.Scatter(
                x=df_filtre["Date"],
                y=df_filtre["Consommation (MW)"],
                name="Consommation (MW)",
                line=dict(color="firebrick")
            ),
            secondary_y=False
        )
        fig4.add_trace(
            go.Scatter(
                x=df_filtre["Date"],
                y=df_filtre["Production (MW)"],
                name="Production (MW)",
                line=dict(color="teal")
            ),
            secondary_y=True
        )

        fig4.update_layout(
            title=f"Production vs Consommation en {region_selection} - {annee_selection}",
            xaxis_title="Date",
            height=500,
            template="plotly_white",
            legend_title="Attribut"
        )
        fig4.update_yaxes(title_text="Consommation (MW)", secondary_y=False)
        fig4.update_yaxes(title_text="Production (MW)", secondary_y=True)
        st.plotly_chart(fig4, use_container_width=True)

    elif option == "Répartition production par filière":
        st.subheader("📊 Répartition de la production électrique par source dans le temps")

        colonnes_filieres = [
            "Thermique (MW)", "Nucléaire (MW)", "Eolien (MW)",
            "Solaire (MW)", "Hydraulique (MW)"
        ]

        annees = sorted(df["Date"].dt.year.unique())
        regions = ["France"] + sorted(df["Région"].dropna().unique())
        col1, col2 = st.columns(2)
        with col1:
            annee_selection = st.selectbox("Sélectionnez une année :", annees, key="filiere_annee")
        with col2:
            region_selection = st.selectbox("Sélectionnez une région :", regions, key="filiere_region")

        # ➤ Filtrage de l'année
        df_filtre = df[df["Date"].dt.year == annee_selection].copy()

        # ➤ Agrégation France ou filtrage régional
        if region_selection == "France":
            df_filtre = df_filtre.groupby("Date")[colonnes_filieres].sum().reset_index()
        else:
            df_filtre = df_filtre[df_filtre["Région"] == region_selection]

        # ➤ Tracé
        fig = go.Figure()
        for col in colonnes_filieres:
            fig.add_trace(go.Scatter(
                x=df_filtre["Date"],
                y=df_filtre[col],
                mode="lines",
                name=col
            ))

        fig.update_layout(
            title=f"Répartition de la production par filière en {region_selection} - {annee_selection}",
            xaxis_title="Date - Heure",
            yaxis_title="Valeur (MW)",
            height=600,
            template="plotly_white",
            legend_title="Filière"
        )
        st.plotly_chart(fig, use_container_width=True)


###----------------------------- PAGE 2 -----------------------------------------###
if page == "Cartographie":
    import folium
    import json
    import branca.colormap as cm
    from streamlit_folium import folium_static

    st.title("🗺️ Répartition de la consommation d'électricité française par région")

    # ➤ Préparation des données
    df.rename(columns={"Date - Heure": "Date"}, inplace=True)
    df['Date'] = pd.to_datetime(df['Date'])
    df['année'] = df['Date'].dt.year
    df['Energie (TWh)'] = (df['Consommation (MW)'] * 0.5) / 100_0000  # en TWh

    # ➤ Sélection année uniquement
    annees_disponibles = sorted(df['année'].unique())
    annee = st.selectbox("Sélectionnez une année :", annees_disponibles, index=len(annees_disponibles) - 1)

    # ➤ Données filtrées uniquement par année
    df_filtre = df[df['année'] == annee]
    conso_region = df_filtre.groupby('Région')['Energie (TWh)'].sum().reset_index()
    conso_region = conso_region.sort_values(by='Energie (TWh)', ascending=False)
    conso_region['Energie (TWh)'] = conso_region['Energie (TWh)'].round(2)
    conso_region['label'] = conso_region['Energie (TWh)'].apply(lambda x: f"{x:,.2f}".replace(",", " "))

    # ➤ Chargement des frontières régionales (GeoJSON)
    with open("regions.geojson", encoding="utf-8") as f:
        geojson_data = json.load(f)

    # ➤ Création d’un dictionnaire {nom_region: consommation}
    conso_dict = dict(zip(conso_region["Région"], conso_region["Energie (TWh)"]))

    # ➤ Palette de couleurs
    min_val = conso_region["Energie (TWh)"].min()
    max_val = conso_region["Energie (TWh)"].max()
    colormap = cm.LinearColormap(colors=["#d0e1f9", "#002147"], vmin=min_val, vmax=max_val)
    colormap.caption = "Consommation moyenne (TWh)"

    # ➤ Carte folium
    m = folium.Map(location=[46.6, 2.2], zoom_start=6, tiles="cartodb positron")

    folium.GeoJson(
        geojson_data,
        name="Consommation",
        style_function=lambda feature: {
            'fillColor': colormap(conso_dict.get(feature["properties"]["nom"], 0)),
            'color': 'black',
            'weight': 0.7,
            'fillOpacity': 0.7,
        },
        highlight_function=lambda feature: {
            'fillOpacity': 0.9,
            'weight': 2,
            'color': 'black'
        },
        tooltip=folium.GeoJsonTooltip(
            fields=["nom"],
            aliases=["Région :"],
            localize=True,
            sticky=True,
            labels=True,
            toLocaleString=True,
            style=("background-color: white; color: #333; font-family: Arial; font-size: 13px; padding: 8px;")
        )
    ).add_to(m)

    # ➤ Ajouter les valeurs chiffrées comme info-bulle personnalisée
    for _, row in conso_region.iterrows():
        region = row["Région"]
        valeur = row["Energie (TWh)"]
        coords = {
            "Île-de-France": [48.85, 2.35],
            "Provence-Alpes-Côte d'Azur": [43.9, 6.07],
            "Auvergne-Rhône-Alpes": [45.76, 4.83],
            "Nouvelle-Aquitaine": [44.84, -0.58],
            "Occitanie": [43.6, 1.44],
            "Bretagne": [48.2, -2.9],
            "Grand Est": [48.7, 6.18],
            "Hauts-de-France": [50.6, 3.05],
            "Pays de la Loire": [47.2, -1.55],
            "Normandie": [49.2, -0.37],
            "Centre-Val de Loire": [47.9, 1.9],
            "Bourgogne-Franche-Comté": [47.3, 5.04],
            "Corse": [42.0, 9.01]
        }.get(region, [46.6, 2.2])

        folium.Marker(
            location=coords,
            tooltip=f"<b>{region}</b><br>{valeur:.2f} TWh",
            icon=folium.Icon(icon="info-sign", color="blue")
        ).add_to(m)

    # ➤ CSS pour déplacer la légende en bas à gauche
    m.get_root().html.add_child(folium.Element("""
    <style>
    .leaflet-control.leaflet-control-color-scale {
        bottom: 10px !important;
        top: auto !important;
        left: 10px !important;
        right: auto !important;
    }
    </style>
    """))
    colormap.add_to(m)

    # ➤ Affichage final
    folium_static(m, width=1000, height=700)

###----------------------------- PAGE 3 -----------------------------------------###
###----------------------------- PAGE 3 -----------------------------------------###
###----------------------------- PAGE 3 -----------------------------------------###
if page == "Population":
    df_pop = pd.read_csv("df_demo.csv")

    st.title("🌍 Changements démographiques en France Métropolitaine")
    st.write("Analyse croisée de la population, du PIB et de la consommation d'énergie entre 2013 et 2022.")

    regions = sorted(df_pop['Région'].dropna().unique(), key=lambda x: (x != "France", x))
    region_select = st.selectbox("Choisissez une région :", options=regions, index=0)

    region_data = df_pop[df_pop['Région'] == region_select]

    fig = make_subplots(
        rows=2, cols=2,
        specs=[[{}, {}], [{"colspan": 2}, None]],
        subplot_titles=('Population', 'PIB', 'Consommation Moyenne Annuelle (MWh)'),
        vertical_spacing=0.12
    )

    # ➤ Population + tendance
    fig.add_trace(go.Scatter(x=region_data['Year'], y=region_data['Population'],
                             mode='lines', name='Population', line=dict(color='teal')),
                  row=1, col=1)
    pop_trend = np.polyval(np.polyfit(region_data['Year'], region_data['Population'], 1), region_data['Year'])
    fig.add_trace(go.Scatter(x=region_data['Year'], y=pop_trend,
                             mode='lines', name='Population Trend', line=dict(color='MediumTurquoise', dash='dash')),
                  row=1, col=1)

    # ➤ PIB + tendance
    fig.add_trace(go.Bar(x=region_data['Year'], y=region_data['PIB/hab'], name='PIB/hab', marker=dict(color='green')),
                  row=1, col=2)
    fig.add_trace(go.Bar(x=region_data['Year'], y=region_data['PIB/emp'], name='PIB/emp', marker=dict(color='darkgreen')),
                  row=1, col=2)
    fig.update_layout(barmode='stack')

    fig.add_trace(go.Scatter(x=region_data['Year'],
                             y=np.polyval(np.polyfit(region_data['Year'], region_data['PIB/hab'], 1), region_data['Year']),
                             mode='lines', name='PIB/hab Trend', line=dict(color='lightgreen', dash='dash')),
                  row=1, col=2)

    fig.add_trace(go.Scatter(x=region_data['Year'],
                             y=np.polyval(np.polyfit(region_data['Year'], region_data['PIB/emp'], 1), region_data['Year']),
                             mode='lines', name='PIB/emp Trend', line=dict(color='lightgreen', dash='dash')),
                  row=1, col=2)

    # ➤ Consommation + tendance
    fig.add_trace(go.Scatter(x=region_data['Year'], y=region_data['Consommation Moyenne Annuelle (MWh)'],
                             mode='lines', name='Consommation', line=dict(color='firebrick')),
                  row=2, col=1)

    conso_trend = np.polyval(np.polyfit(region_data['Year'], region_data['Consommation Moyenne Annuelle (MWh)'], 1),
                             region_data['Year'])
    fig.add_trace(go.Scatter(x=region_data['Year'], y=conso_trend,
                             mode='lines', name='Conso Trend', line=dict(color='lightcoral', dash='dash')),
                  row=2, col=1)

    fig.update_layout(height=800, showlegend=False)
    fig.update_xaxes(title_text="Année", row=2, col=1)
    fig.update_yaxes(title_text="Population", row=1, col=1)
    fig.update_yaxes(title_text="PIB/hab", row=1, col=2)
    fig.update_yaxes(title_text="Conso Moyenne (MWh)", row=2, col=1)

    st.plotly_chart(fig, use_container_width=True)


###----------------------------- PAGE 4 -----------------------------------------###

elif page == "Secteur d’activité":
    import streamlit as st
    import pandas as pd
    import plotly.graph_objects as go
    from PIL import Image

    # 🔹 Titre et description
    st.title("🏭 Répartition des données selon le secteur d’activité")
    st.markdown("""
    Cette illustration présente la façon dont les données de consommation annuelles sont reconstituées
    à différents niveaux géographiques (IRIS, commune, EPCI, région) selon les millésimes et les sources.

    - Jusqu’à 2017, seul le **référentiel géographique 2021 (INSEE)** est utilisé.
    - À partir de 2018, on utilise le **référentiel de l’année N**, combinant les sources **SDES** et **Enedis**.
    """)

    # 🔹 Affichage image
    image = Image.open("Secteur.png")
    st.image(image, caption="Sources et référentiels utilisés pour les données de consommation", use_container_width=True)

    # 🔹 Chargement des données
    df = pd.read_csv("nouveau_df.csv")

    # 🔹 Menu simplifié
    regions_dict = {
        "Île-de-France": "Tertiaire",
        "Grand Est": "Industriel",
        "Hauts-de-France": "Industriel",
        "Auvergne-Rhône-Alpes": "Tous",
        "Bourgogne-Franche-Comté": "Tous",
        "Centre-Val de Loire": "Tous",
        "Nouvelle-Aquitaine": "Tous",
        "Occitanie": "Tous",
        "Pays de la Loire": "Tous",
        "Provence-Alpes-Côte d'Azur": "Tous",
        "Bretagne": "Tous",
        "Normandie": "Tous"
    }

    options = ["France - Tous Secteurs"] + [
        f"{secteur} : {region}" if secteur != "Tous" else f"{region}" for region, secteur in regions_dict.items()
    ]
    option = st.selectbox("Choisissez une visualisation :", options)

    # 🔹 Fonction de visualisation
    def plot_sector(region=None, titre_region="France"):
        data = df.copy()
        if region:
            data = data[(data["Nom Région"] == region) & (data["Année"].between(2018, 2022))]
        grouped = data.groupby(["Année", "CODE GRAND SECTEUR"])["Conso totale(en GWh)"].sum().reset_index()

        fig = go.Figure()
        for secteur in grouped["CODE GRAND SECTEUR"].unique():
            secteur_data = grouped[grouped["CODE GRAND SECTEUR"] == secteur]
            fig.add_trace(go.Bar(
                x=secteur_data["Année"],
                y=secteur_data["Conso totale(en GWh)"],
                name=secteur
            ))

        fig.update_layout(
            barmode='group',
            title=f"Consommation par secteur - {titre_region}",
            xaxis_title="Année",
            yaxis_title="Consommation (GWh)",
            legend_title="Secteur"
        )
        st.plotly_chart(fig, use_container_width=True)

    # 🔹 Affichage graphique selon la sélection
    if option == "France - Tous Secteurs":
        plot_sector()
    else:
        selected_region = option.split(":")[-1].strip()
        plot_sector(region=selected_region, titre_region=option)



    
###----------------------------- PAGE 5 -----------------------------------------###

elif page == "Température":
    import streamlit as st
    from PIL import Image

    st.title("🌡️ Lien entre Température et Consommation d'Énergie")

    st.markdown("""
    Ce graphique illustre la **relation entre la température moyenne mensuelle et la consommation d’énergie** 
    pour chaque région française.

    - Les températures plus basses entraînent généralement une **hausse de la consommation** (chauffage).
    - On observe des différences de sensibilité selon les régions.

    _Source : données météorologiques et énergétiques croisées par mois et par région._
    """)

    image_path = "temperature.png"
    image = Image.open(image_path)

    st.image(image, caption="Consommation vs Température par région", use_container_width=True)
    image_path = "temperature2.png"
    image = Image.open(image_path)

    st.image(image, caption="Consommation vs Température par région", use_container_width=True)


###----------------------------- PAGE 6 -----------------------------------------###

if page == "Modélisation":
    import json
    import joblib
    import pandas as pd
    import plotly.express as px
    import plotly.graph_objects as go
    import streamlit as st

    st.title("🎯 Évaluation du Modèle de Régression")

    # ➤ Choix du type de modélisation
    mode = st.radio("Type de modélisation :", ["Modélisation Classique", "Modélisation avec Température"], horizontal=True)

    suffix = "" if mode == "Modélisation Classique" else "_m"

    # ➤ Sélecteur de modèle
    model_choice = st.selectbox("Choisissez un modèle :", ["Random Forest", "Gradient Boosting", "XGBoost", "LightGBM"])

    # ➤ Fichiers associés
    model_files = {
        "Random Forest": {
            "model": f"random_forest_model_tuned{suffix}.joblib",
            "preds": f"predictions_all_models_tuned{suffix}.csv"
        },
        "Gradient Boosting": {
            "model": f"gradient_boosting_model_tuned{suffix}.joblib",
            "preds": f"predictions_all_models_tuned{suffix}.csv"
        },
        "XGBoost": {
            "model": f"xgboost_model_tuned{suffix}.joblib",
            "preds": f"predictions_all_models_tuned{suffix}.csv"
        },
        "LightGBM": {
            "model": f"lightgbm_model_tuned{suffix}.joblib",
            "preds": f"predictions_all_models_tuned{suffix}.csv"
        }
    }

    scores_file = f"scores_models_tuned{suffix}.json"

    # ➤ Chargement des scores
    with open(scores_file, "r") as f:
        all_scores = json.load(f)

    model_mapping = {
        "Random Forest": "random_forest",
        "Gradient Boosting": "gradient_boosting",
        "XGBoost": "xgboost",
        "LightGBM": "lightgbm"
    }

    model_key = model_mapping[model_choice]
    model_scores = all_scores[model_key]

    # ➤ Affichage des scores
    st.subheader(f"📊 Scores du modèle {model_choice}")
    col1, col2 = st.columns(2)
    col1.metric("Score Entraînement", f"{model_scores['train_score']:.4f}")
    col2.metric("Score Test", f"{model_scores['test_score']:.4f}")

    # ➤ Chargement du modèle
    model = joblib.load(model_files[model_choice]["model"])

    # ➤ Chargement des prédictions
    df_pred = pd.read_csv(model_files[model_choice]["preds"])
    df_pred = df_pred[df_pred["modèle"] == model_choice]

    # ➤ Colonnes dynamiques
    y_true_col = [col for col in df_pred.columns if "y_true" in col][0]
    y_pred_col = [col for col in df_pred.columns if "y_pred" in col][0]
    y_true = df_pred[y_true_col]
    y_pred = df_pred[y_pred_col]

    # ➤ Graphique 1 : Réel vs Prédit
    st.subheader("📈 Valeurs Réelles vs Prédites")
    fig1 = px.scatter(
        x=y_true, y=y_pred,
        labels={"x": "Valeurs Réelles", "y": "Valeurs Prédites"},
        title="Réel vs Prédit",
        opacity=0.6
    )
    fig1.add_trace(go.Scatter(
        x=[y_true.min(), y_true.max()],
        y=[y_true.min(), y_true.max()],
        mode="lines",
        line=dict(dash="dash", color="black"),
        showlegend=False
    ))
    st.plotly_chart(fig1, use_container_width=True)

    # ➤ Graphique 2 : Évolution dans le temps
    st.subheader("📊 Évolution des 300 premiers points")
    fig2 = go.Figure()
    fig2.add_trace(go.Scatter(y=y_true[:300], mode='lines', name='Réelles', line=dict(color="blue")))
    fig2.add_trace(go.Scatter(y=y_pred[:300], mode='lines', name='Prédites', line=dict(color="skyblue")))
    fig2.update_layout(
        title="300 premiers points : Réelles vs Prédites",
        xaxis_title="Index",
        yaxis_title="Consommation"
    )
    st.plotly_chart(fig2, use_container_width=True)



###----------------------------- PAGE 7 -----------------------------------------###

if page == "Comparaison des modèles":
    import json
    import pandas as pd
    import plotly.express as px
    import streamlit as st

    st.title("📊 Comparaison des Modèles de Régression")

    # ➤ Sélecteur du type de modélisation
    mode = st.radio("Type de modélisation :", ["Modélisation Classique", "Modélisation avec Température"], horizontal=True)
    suffix = "" if mode == "Modélisation Classique" else "_m"

    # ➤ Chargement du fichier des scores
    scores_file = f"scores_models_tuned{suffix}.json"
    with open(scores_file, "r") as f:
        all_scores = json.load(f)

    # ➤ Création du DataFrame
    df_scores = pd.DataFrame(all_scores).T
    df_scores_sorted = df_scores.sort_values("test_score", ascending=False)

    # ➤ Affichage du tableau
    st.subheader("📋 Tableau comparatif des scores")
    st.dataframe(df_scores_sorted.style.format("{:.4f}"))

    # ➤ Transformation pour graphique
    df_long = df_scores_sorted.reset_index().melt(
        id_vars='index',
        var_name='Type de score',
        value_name='Score'
    )
    df_long.rename(columns={'index': 'Modèle'}, inplace=True)

    # ➤ Affichage graphique
    st.subheader("📈 Comparaison graphique des scores")
    fig = px.bar(
        df_long,
        x="Modèle",
        y="Score",
        color="Type de score",
        barmode="group",
        title=f"Comparaison des Scores ({mode})"
    )
    st.plotly_chart(fig, use_container_width=True)

###----------------------------- PAGE 8 -----------------------------------------###
if page == "Prédiction consommation":
    st.header("🔋 Prédiction de l'Énergie (TWh) — Données Classiques")

    try:
        df_pred = pd.read_csv("predictions_all_models_tuned.csv")
    except FileNotFoundError:
        st.error("❌ Fichier 'predictions_all_models_tuned.csv' introuvable.")
    else:
        # Prétraitement
        df_pred["Date"] = pd.to_datetime(df_pred["Date"])
        df_pred["Année"] = df_pred["Date"].dt.year
        df_pred["Mois"] = df_pred["Date"].dt.month
        df_pred["energie_reelle"] = (df_pred["y_true"] * 0.5) / 1_000_000
        df_pred["energie_predite"] = (df_pred["y_pred"] * 0.5) / 1_000_000

        # Sélections utilisateur
        annee = st.selectbox("📅 Choisissez une année :", sorted(df_pred [df_pred["Année"]>= 2013]["Année"].unique()), key="annee_classique")
        modele = st.selectbox("🧠 Choisissez un modèle :", df_pred["modèle"].unique().tolist(), key="modele_classique")

        df_filtered = df_pred[(df_pred["Année"] == annee) & (df_pred["modèle"] == modele)].copy()

        # Coefficient d'extrapolation
        coeff = 5
        df_filtered["energie_reelle"] *= coeff
        df_filtered["energie_predite"] *= coeff

        energie_totale = df_filtered[["energie_reelle", "energie_predite"]].sum().round(2)

        # Affichage des totaux
        col1, col2 = st.columns(2)
        col1.metric("⚡ Énergie réelle (TWh)", f"{energie_totale['energie_reelle']}")
        col2.metric("🔮 Énergie prédite (TWh)", f"{energie_totale['energie_predite']}")

        # 📊 Graphique mensuel
        df_mensuel = df_filtered.groupby("Mois")[["energie_reelle", "energie_predite"]].sum().reset_index()

        st.subheader("📊 Énergie mensuelle")
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=df_mensuel["Mois"], y=df_mensuel["energie_reelle"], mode="lines+markers", name="Réelle"))
        fig.add_trace(go.Scatter(x=df_mensuel["Mois"], y=df_mensuel["energie_predite"], mode="lines+markers", name="Prédite"))
        fig.update_layout(
            xaxis=dict(
                tickvals=list(range(1, 13)),
                ticktext=["Jan", "Fév", "Mars", "Avr", "Mai", "Juin", "Juil", "Août", "Sep", "Oct", "Nov", "Déc"]
            ),
            xaxis_title="Mois",
            yaxis_title="Énergie (TWh)",
            height=500
        )
        st.plotly_chart(fig, use_container_width=True)

        # 🔽 Export mensuel
        st.download_button(
            "📥 Télécharger les données mensuelles",
            data=df_mensuel.to_csv(index=False).encode("utf-8"),
            file_name=f"mensuel_{modele}_{annee}.csv",
            mime="text/csv"
        )

        # 📉 Zoom journalier sur le dernier mois
        dernier_mois = df_filtered["Mois"].max()
        df_last = df_filtered[df_filtered["Mois"] == dernier_mois].copy()
        df_last["Jour"] = df_last["Date"].dt.date
        df_daily = df_last.groupby("Jour")[["energie_reelle", "energie_predite"]].sum().reset_index()

        st.subheader(f"📉 Énergie journalière — Mois {dernier_mois}/{annee}")
        fig2 = go.Figure()
        fig2.add_trace(go.Scatter(x=df_daily["Jour"], y=df_daily["energie_reelle"], mode="lines+markers", name="Réelle"))
        fig2.add_trace(go.Scatter(x=df_daily["Jour"], y=df_daily["energie_predite"], mode="lines+markers", name="Prédite"))
        fig2.update_layout(
            xaxis_title="Jour",
            yaxis_title="Énergie (TWh)",
            height=500
        )
        st.plotly_chart(fig2, use_container_width=True)


###----------------------------- PAGE 9 -----------------------------------------###
from PIL import Image
if page == "Modèles avec 10% vs 50% des données":
    st.subheader("📊 Comparaison des modèles : 10% vs 50% des données")
    st.subheader("Modèles avec 10% de données")
    image = Image.open("model10pct.png")
    st.image(image, caption="Scores modèles (10% des données)", use_container_width=True)
    st.subheader("Modèles avec 50% de données")
    image = Image.open("model50pct.png")
    st.image(image, caption="Scores modèles (50% des données)", use_container_width=True)


    st.subheader("📊 Comparaison des modèles avec Température : 10% vs 50% des données")
    st.subheader("Modèles avec 10% de données")
    image = Image.open("model10pct_m.png")
    st.image(image, caption="Scores modèles (10% des données)", use_container_width=True)
    st.subheader("Modèles avec 50% de données")
    image = Image.open("model50pct_m.png")
    st.image(image, caption="Scores modèles (50% des données)", use_container_width=True)
###----------------------------- PAGE 10 -----------------------------------------###

if page == "Prédiction avec température":
    st.header("🌡️ Prédiction de l'Énergie (TWh) — Avec Température")

    try:
        df_pred = pd.read_csv("predictions_all_models_tuned_m.csv")
    except FileNotFoundError:
        st.error("❌ Fichier 'predictions_all_models_tuned_m.csv' introuvable.")
    else:
        # Prétraitement
        df_pred["Date"] = pd.to_datetime(df_pred["Date"])
        df_pred["Année"] = df_pred["Date"].dt.year
        df_pred["Mois"] = df_pred["Date"].dt.month
        df_pred["energie_reelle"] = (df_pred["y_true"] * 0.5) / 1_000_000
        df_pred["energie_predite"] = (df_pred["y_pred"] * 0.5) / 1_000_000

        # Sélections utilisateur
        annee = st.selectbox("📅 Choisissez une année :", sorted(df_pred [df_pred["Année"]>2018]["Année"].unique()), key="annee_temp")
        modele = st.selectbox("🧠 Choisissez un modèle :", df_pred["modèle"].unique().tolist(), key="modele_temp")

        df_filtered = df_pred[(df_pred["Année"] == annee) & (df_pred["modèle"] == modele)].copy()

        # Coefficient d'extrapolation
        coeff = 5
        df_filtered["energie_reelle"] *= coeff
        df_filtered["energie_predite"] *= coeff

        energie_totale = df_filtered[["energie_reelle", "energie_predite"]].sum().round(2)

        # Affichage des totaux
        col1, col2 = st.columns(2)
        col1.metric("⚡ Énergie réelle (TWh)", f"{energie_totale['energie_reelle']}")
        col2.metric("🔮 Énergie prédite (TWh)", f"{energie_totale['energie_predite']}")

        # 📊 Graphique mensuel
        df_mensuel = df_filtered.groupby("Mois")[["energie_reelle", "energie_predite"]].sum().reset_index()

        st.subheader("📊 Énergie mensuelle")
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=df_mensuel["Mois"], y=df_mensuel["energie_reelle"], mode="lines+markers", name="Réelle"))
        fig.add_trace(go.Scatter(x=df_mensuel["Mois"], y=df_mensuel["energie_predite"], mode="lines+markers", name="Prédite"))
        fig.update_layout(
            xaxis=dict(
                tickvals=list(range(1, 13)),
                ticktext=["Jan", "Fév", "Mars", "Avr", "Mai", "Juin", "Juil", "Août", "Sep", "Oct", "Nov", "Déc"]
            ),
            xaxis_title="Mois",
            yaxis_title="Énergie (TWh)",
            height=500
        )
        st.plotly_chart(fig, use_container_width=True)

        # 🔽 Export mensuel
        st.download_button(
            "📥 Télécharger les données mensuelles",
            data=df_mensuel.to_csv(index=False).encode("utf-8"),
            file_name=f"mensuel_{modele}_{annee}.csv",
            mime="text/csv"
        )

        # 📉 Zoom journalier sur le dernier mois
        dernier_mois = df_filtered["Mois"].max()
        df_last = df_filtered[df_filtered["Mois"] == dernier_mois].copy()
        df_last["Jour"] = df_last["Date"].dt.date
        df_daily = df_last.groupby("Jour")[["energie_reelle", "energie_predite"]].sum().reset_index()

        st.subheader(f"📉 Énergie journalière — Mois {dernier_mois}/{annee}")
        fig2 = go.Figure()
        fig2.add_trace(go.Scatter(x=df_daily["Jour"], y=df_daily["energie_reelle"], mode="lines+markers", name="Réelle"))
        fig2.add_trace(go.Scatter(x=df_daily["Jour"], y=df_daily["energie_predite"], mode="lines+markers", name="Prédite"))
        fig2.update_layout(
            xaxis_title="Jour",
            yaxis_title="Énergie (TWh)",
            height=500
        )
        st.plotly_chart(fig2, use_container_width=True)

###----------------------------- PAGE 10 -----------------------------------------###
if page == "Conclusion":
    st.markdown("""
    ### 🎯 Conclusion

    1- La consommation et la production d’énergie varient fortement selon les régions françaises.

    2- Les données économiques et démographiques n’ont pas amélioré significativement les prédictions.

    3- La **température moyenne** s’est révélée être le facteur le plus pertinent.

    4- Le **Random Forest avec température** a donné les meilleurs résultats après optimisation.

    📌 Les prédictions sont fiables à **court terme**, mais moins adaptées au **long terme**.

    🔎 Pour affiner les prédictions futures, il serait utile d’explorer davantage l’impact de facteurs tels que :

    - Le **changement climatique**
    - Les **politiques de sobriété énergétique**
    """)