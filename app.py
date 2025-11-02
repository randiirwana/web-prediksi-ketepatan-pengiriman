from flask import Flask, render_template, request, jsonify
import pandas as pd
import numpy as np
import plotly.graph_objs as go
import plotly.utils
import json
import joblib
import os
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_curve, roc_auc_score, confusion_matrix
import seaborn as sns
import matplotlib.pyplot as plt

app = Flask(__name__)

# Load atau train model
def get_model():
    model_path = 'model_rf.pkl'
    if os.path.exists(model_path):
        model = joblib.load(model_path)
        return model, True
    else:
        # Train model baru
        df = pd.read_csv('DataCustomer.csv')
        df_encoded = pd.get_dummies(df, drop_first=True)
        X = df_encoded.drop('Reached.on.Time_Y.N', axis=1)
        y = df_encoded['Reached.on.Time_Y.N']
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )
        model = RandomForestClassifier(
            n_estimators=200,
            max_depth=6,
            random_state=42
        )
        model.fit(X_train, y_train)
        joblib.dump(model, model_path)
        return model, False

# Load data untuk grafik
def load_data():
    return pd.read_csv('DataCustomer.csv')

# Generate grafik interaktif
def generate_charts():
    df = load_data()
    charts = {}
    
    # 1. Distribusi Ketepatan Waktu Pengiriman
    time_dist = df['Reached.on.Time_Y.N'].value_counts().sort_index()
    fig1 = go.Figure(data=[
        go.Bar(
            x=['Telat (0)', 'Tepat Waktu (1)'],
            y=[time_dist.get(0, 0), time_dist.get(1, 0)],
            marker_color=['#e74c3c', '#27ae60'],
            text=[time_dist.get(0, 0), time_dist.get(1, 0)],
            textposition='outside'
        )
    ])
    fig1.update_layout(
        title='Distribusi Ketepatan Waktu Pengiriman',
        xaxis_title='Status Pengiriman',
        yaxis_title='Jumlah Pesanan',
        template='plotly_white',
        height=400
    )
    charts['time_distribution'] = json.dumps(fig1, cls=plotly.utils.PlotlyJSONEncoder)
    
    # 2. Distribusi berdasarkan Warehouse Block
    warehouse_dist = df['Warehouse_block'].value_counts()
    fig2 = go.Figure(data=[
        go.Bar(
            x=warehouse_dist.index,
            y=warehouse_dist.values,
            marker_color='#3498db',
            text=warehouse_dist.values,
            textposition='outside'
        )
    ])
    fig2.update_layout(
        title='Distribusi Pesanan per Warehouse Block',
        xaxis_title='Warehouse Block',
        yaxis_title='Jumlah Pesanan',
        template='plotly_white',
        height=400
    )
    charts['warehouse'] = json.dumps(fig2, cls=plotly.utils.PlotlyJSONEncoder)
    
    # 3. Distribusi Mode of Shipment
    shipment_dist = df['Mode_of_Shipment'].value_counts()
    fig3 = go.Figure(data=[
        go.Pie(
            labels=shipment_dist.index,
            values=shipment_dist.values,
            hole=0.4
        )
    ])
    fig3.update_layout(
        title='Distribusi Mode of Shipment',
        template='plotly_white',
        height=400
    )
    charts['shipment'] = json.dumps(fig3, cls=plotly.utils.PlotlyJSONEncoder)
    
    # 4. Customer Rating Distribution
    rating_dist = df['Customer_rating'].value_counts().sort_index()
    fig4 = go.Figure(data=[
        go.Bar(
            x=rating_dist.index.astype(str),
            y=rating_dist.values,
            marker_color='#9b59b6',
            text=rating_dist.values,
            textposition='outside'
        )
    ])
    fig4.update_layout(
        title='Distribusi Customer Rating',
        xaxis_title='Rating',
        yaxis_title='Jumlah',
        template='plotly_white',
        height=400
    )
    charts['rating'] = json.dumps(fig4, cls=plotly.utils.PlotlyJSONEncoder)
    
    # 5. Correlation Matrix
    numeric_cols = ['Customer_care_calls', 'Customer_rating', 'Cost_of_the_Product',
                    'Prior_purchases', 'Discount_offered', 'Weight_in_gms', 
                    'Reached.on.Time_Y.N']
    corr = df[numeric_cols].corr()
    fig5 = go.Figure(data=go.Heatmap(
        z=corr.values.tolist(),
        x=corr.columns.tolist(),
        y=corr.columns.tolist(),
        colorscale='RdBu',
        zmid=0,
        text=corr.values.round(2).tolist(),
        texttemplate='%{text}',
        textfont={"size":10},
        hovertemplate='%{x}<br>%{y}<br>Korelasi: %{z:.2f}<extra></extra>'
    ))
    fig5.update_layout(
        title='Korelasi antar Fitur Numerik',
        template='plotly_white',
        height=500,
        xaxis={'side': 'bottom'},
        yaxis={'autorange': 'reversed'}
    )
    charts['correlation'] = json.dumps(fig5, cls=plotly.utils.PlotlyJSONEncoder)
    
    # 6. Feature Importance (jika model sudah ada)
    try:
        model, _ = get_model()
        df_encoded = pd.get_dummies(df, drop_first=True)
        X = df_encoded.drop('Reached.on.Time_Y.N', axis=1)
        importances = pd.Series(model.feature_importances_, index=X.columns)
        top_features = importances.sort_values(ascending=False).head(10)
        
        fig6 = go.Figure(data=[
            go.Bar(
                x=top_features.values,
                y=top_features.index,
                orientation='h',
                marker_color='#16a085',
                text=top_features.values.round(4),
                textposition='outside'
            )
        ])
        fig6.update_layout(
            title='Top 10 Fitur Penting dalam Model',
            xaxis_title='Tingkat Kepentingan',
            yaxis_title='Fitur',
            template='plotly_white',
            height=500
        )
        charts['feature_importance'] = json.dumps(fig6, cls=plotly.utils.PlotlyJSONEncoder)
    except:
        pass
    
    return charts

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/analytics')
def analytics():
    charts = generate_charts()
    return render_template('analytics.html', charts=charts)

@app.route('/predict', methods=['POST'])
def predict():
    try:
        data = request.json
        
        # Load model
        model, _ = get_model()
        
        # Load data untuk encoding
        df = pd.read_csv('DataCustomer.csv')
        df_encoded = pd.get_dummies(df, drop_first=True)
        
        # Buat dataframe dari input
        input_data = pd.DataFrame([{
            'Warehouse_block': data['warehouse_block'],
            'Mode_of_Shipment': data['mode_of_shipment'],
            'Customer_care_calls': int(data['customer_care_calls']),
            'Customer_rating': int(data['customer_rating']),
            'Cost_of_the_Product': int(data['cost_of_product']),
            'Prior_purchases': int(data['prior_purchases']),
            'Product_importance': data['product_importance'],
            'Gender': data['gender'],
            'Discount_offered': int(data['discount_offered']),
            'Weight_in_gms': int(data['weight_in_gms'])
        }])
        
        # Encode input data
        input_encoded = pd.get_dummies(input_data)
        
        # Align columns dengan training data
        for col in df_encoded.drop('Reached.on.Time_Y.N', axis=1).columns:
            if col not in input_encoded.columns:
                input_encoded[col] = 0
        
        input_encoded = input_encoded[df_encoded.drop('Reached.on.Time_Y.N', axis=1).columns]
        
        # Prediksi
        prediction = model.predict(input_encoded)[0]
        probability = model.predict_proba(input_encoded)[0]
        
        result = {
            'prediction': int(prediction),
            'probability_on_time': float(probability[1]),
            'probability_late': float(probability[0]),
            'message': 'Tepat Waktu' if prediction == 1 else 'Terlambat'
        }
        
        return jsonify(result)
    
    except Exception as e:
        return jsonify({'error': str(e)}), 400

if __name__ == '__main__':
    port = int(os.environ.get('PORT', 5000))
    app.run(debug=False, host='0.0.0.0', port=port)

