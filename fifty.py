import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error

play_le = LabelEncoder()
opp_le = LabelEncoder()
file = pd.read_csv('ipl_player_match_stats_2026_sample.csv')
for team, group in file.groupby('team'):
    print(f'\n {team}:')
    players = group['player'].unique()
    for player in players:
        print(f'- {player}')
file['player'] = file['player'].str.lower()
file['opponent'] = file['opponent'].str.lower()
file = file.dropna(subset=['player', 'opponent', 'bat_balls', 'bat_runs'])
file['player'] = play_le.fit_transform(file['player'])
file['opponent'] = opp_le.fit_transform(file['opponent'])
y = file['bat_runs']
features = ['player','opponent','bat_balls']
x = file[features]

x_train, x_valid, y_train, y_valid = train_test_split(x,y,random_state=42)

model = RandomForestRegressor(n_estimators=500,random_state=42,max_depth=10,min_samples_leaf=2)
model.fit(x_train,y_train)
bat_in = input('Player name from the presented roster: ').strip().lower()
opp = input('Name of the opposition: ').strip().lower()
ball_fcd = int(input('Number of balls player faces: '))

if bat_in in play_le.classes_:
    plyr = play_le.transform([bat_in])[0]
    if opp in opp_le.classes_:
        opnt = opp_le.transform([opp])[0]
        new = pd.DataFrame([[plyr,opnt,ball_fcd]], columns=['player','opponent','bat_balls'])
        pred = model.predict(new)
        data_pred = model.predict(x_valid)
        mae = mean_absolute_error(y_valid,data_pred)
        lower = max(0, pred[0] - mae)
        upper = pred[0] + mae
        print(f'He will score between {lower:.0f} and {upper:.0f}runs')
    else:
        print('No such team exists')
else:
    print('Player not found')
