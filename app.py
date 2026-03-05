import streamlit as st

import pickle

import pandas as pd


# -----------------------------
# Teams and Cities
# -----------------------------
teams = [
    'Sunrisers Hyderabad', 'Mumbai Indians', 'Royal Challengers Bangalore',
    'Kolkata Knight Riders', 'Kings XI Punjab', 'Chennai Super Kings',
    'Rajasthan Royals', 'Delhi Capitals'
]


cities = [
    'Hyderabad', 'Bangalore', 'Mumbai', 'Indore', 'Kolkata', 'Delhi',
    'Chandigarh', 'Jaipur', 'Chennai', 'Cape Town', 'Port Elizabeth',
    'Durban', 'Centurion', 'East London', 'Johannesburg', 'Kimberley',
    'Bloemfontein', 'Ahmedabad', 'Cuttack', 'Nagpur', 'Dharamsala',
    'Visakhapatnam', 'Pune', 'Raipur', 'Ranchi', 'Abu Dhabi',
    'Sharjah', 'Mohali', 'Bengaluru'
]


# -----------------------------
# Load trained model
# -----------------------------
pipe = pickle.load(open('pipe.pkl', 'rb'))


# -----------------------------
# Streamlit UI
# -----------------------------
st.title('🏏 IPL Win Predictor')


# Team selection
col1, col2 = st.columns(2)


with col1:
    batting_team = st.selectbox('Select the Batting Team', sorted(teams))


with col2:
    bowling_team = st.selectbox('Select the Bowling Team', sorted(teams))



# City and target
selected_city = st.selectbox('Select Host City', sorted(cities))

target = st.number_input('Target Runs', min_value=0, step=1)


# Score inputs
col3, col4, col5 = st.columns(3)
with col3:
    score = st.number_input('Current Score', min_value=0, step=1)
with col4:
    overs = st.number_input('Overs Completed', min_value=0.0, max_value=20.0, step=0.1)
with col5:
    wickets = st.number_input('Wickets Out', min_value=0, max_value=10, step=1)

# -----------------------------
# Prediction Button
# -----------------------------
if st.button('Predict Probability'):
    # Calculate features
    runs_left = target - score
    balls_left = max(120 - int(overs * 6), 1)  # avoid division by 0
    wickets_left = 10 - wickets
    crr = score / overs if overs > 0 else 0
    rrr = (runs_left * 6) / balls_left

    # Prepare input for model
    input_df = pd.DataFrame({
        'batting_team': [batting_team],
        'bowling_team': [bowling_team],
        'city': [selected_city],
        'runs_left': [runs_left],
        'balls_left': [balls_left],
        'wickets': [wickets_left],
        'total_runs_x': [target],
        'crr': [crr],
        'rrr': [rrr]
    })

    # Make prediction
    result = pipe.predict_proba(input_df)
    loss = result[0][0]
    win = result[0][1]

    # Show results
    st.subheader(f"{batting_team} Win Probability: {round(win*100)}%")
    st.subheader(f"{bowling_team} Win Probability: {round(loss*100)}%")
