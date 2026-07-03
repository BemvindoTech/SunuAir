import gradio as gr

from model import load_data, clean_data, train_model, predict_cluster


def create_gradio_interface():
    df = load_data()
    df_clean = clean_data(df)
    model, feature_names = train_model(df_clean, n_clusters=3)

    def predict_from_inputs(
        co_gt,
        pt08_s1_co,
        nmhc_gt,
        c6h6_gt,
        pt08_s2_nmhc,
        nox_gt,
        pt08_s3_nox,
        no2_gt,
        pt08_s4_no2,
        pt08_s5_o3,
        t,
        rh,
        ah,
    ) -> str:
        values = [
            co_gt,
            pt08_s1_co,
            nmhc_gt,
            c6h6_gt,
            pt08_s2_nmhc,
            nox_gt,
            pt08_s3_nox,
            no2_gt,
            pt08_s4_no2,
            pt08_s5_o3,
            t,
            rh,
            ah,
        ]
        cluster_id, cluster_center = predict_cluster(model, values)
        if cluster_id == 0:
            quality_message = f"Cluster prédit : {cluster_id} : -> Qualité mauvaise \n"
        elif cluster_id == 1:
            quality_message = f"Cluster prédit : {cluster_id} : -> Qualité moyenne \n"
        else:
            quality_message = f"Cluster prédit : {cluster_id} : -> Qualité bonne \n"
        
        return quality_message + f"Centre du cluster : {cluster_center.round(3).tolist()}"

    inputs = [
        gr.Number(label="CO(GT)", value=2.0),
        gr.Number(label="PT08.S1(CO)", value=1300.0),
        gr.Number(label="NMHC(GT)", value=100.0),
        gr.Number(label="C6H6(GT)", value=10.0),
        gr.Number(label="PT08.S2(NMHC)", value=1000.0),
        gr.Number(label="NOx(GT)", value=150.0),
        gr.Number(label="PT08.S3(NOx)", value=1000.0),
        gr.Number(label="NO2(GT)", value=100.0),
        gr.Number(label="PT08.S4(NO2)", value=1600.0),
        gr.Number(label="PT08.S5(O3)", value=1000.0),
        gr.Number(label="T (°C)", value=15.0),
        gr.Number(label="RH (% RH)", value=50.0),
        gr.Number(label="AH (g/m³)", value=0.75),
    ]

    output = gr.Textbox(label="Résultat de clustering")

    return gr.Interface(
        fn=predict_from_inputs,
        inputs=inputs,
        outputs=output,
        title="SunuAir - Prédiction de cluster qualité de l'air",
        description=(
            "Entrez les mesures et lancez la prédiction de cluster de la qualité de l'air "
            "à partir d'un modèle KMeans entraîné sur le jeu de données AirQuality.csv."
        ),
    )


if __name__ == "__main__":
    app = create_gradio_interface()
    app.launch()
