# Unified NBA Game Prediction System - Fixed SHAP & Multi-Year Data Collection
# Complete system with data collection (2019-2024), advanced modeling, explainable AI, and dashboard

import pandas as pd
import numpy as np
import streamlit as st
import warnings
warnings.filterwarnings('ignore')

# Core ML libraries
from sklearn.model_selection import TimeSeriesSplit, GridSearchCV
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.ensemble import RandomForestClassifier, VotingClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
import xgboost as xgb

# NBA API (optional)
try:
    from nba_api.stats.endpoints import leaguegamefinder, teamgamelogs
    from nba_api.stats.static import teams
    NBA_API_AVAILABLE = True
except ImportError:
    NBA_API_AVAILABLE = False

# Explainable AI (optional)
try:
    import shap
    SHAP_AVAILABLE = True
except ImportError:
    SHAP_AVAILABLE = False

try:
    import lime
    from lime.lime_tabular import LimeTabularExplainer
    LIME_AVAILABLE = True
except ImportError:
    LIME_AVAILABLE = False

# Visualization
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import time
from datetime import datetime, timedelta
import json

class UnifiedDataCollector:
    """
    Unified data collection supporting both real NBA API and synthetic data with multi-year support
    """
    
    def __init__(self):
        self.teams_info = teams.get_teams() if NBA_API_AVAILABLE else []
        self.cache_file = "nba_data_cache.csv"
        
    def collect_data(self, source='auto', seasons=['2019-20', '2020-21', '2021-22', '2022-23', '2023-24'], max_games=1000):
        """
        Collect data from various sources with intelligent fallback - now supports multiple seasons
        """
        if source == 'auto':
            if NBA_API_AVAILABLE:
                try:
                    return self._collect_real_data(seasons, max_games)
                except Exception as e:
                    st.warning(f"NBA API failed: {e}. Using synthetic data.")
                    return self._create_enhanced_synthetic_data(max_games, seasons)
            else:
                return self._create_enhanced_synthetic_data(max_games, seasons)
        elif source == 'api':
            return self._collect_real_data(seasons, max_games)
        else:
            return self._create_enhanced_synthetic_data(max_games, seasons)
    
    def _collect_real_data(self, seasons, max_games):
        """Collect real NBA data with error handling for multiple seasons"""
        print(f"Collecting real NBA data for seasons: {seasons}")
        
        all_games = []
        games_per_season = max_games // len(seasons)
        
        for season in seasons:
            try:
                st.info(f"Collecting data for {season}...")
                game_finder = leaguegamefinder.LeagueGameFinder(
                    season_nullable=season,
                    season_type_nullable='Regular Season'
                )
                
                games_df = game_finder.get_data_frames()[0]
                games_df = games_df.head(games_per_season * 2)  # *2 because each game appears twice
                
                season_games = self._process_real_games(games_df, season)
                all_games.append(season_games)
                
                time.sleep(1)  # Rate limiting between seasons
                
            except Exception as e:
                st.warning(f"Failed to collect data for {season}: {e}")
                continue
        
        if all_games:
            return pd.concat(all_games, ignore_index=True)
        else:
            st.error("Failed to collect any real NBA data. Using synthetic data.")
            return self._create_enhanced_synthetic_data(max_games, seasons)
    
    def _process_real_games(self, games_df, season):
        """Process NBA API data into consistent format"""
        games_list = []
        game_ids = games_df['GAME_ID'].unique()
        
        for game_id in game_ids[:200]:  # Limit for performance
            game_teams = games_df[games_df['GAME_ID'] == game_id]
            
            if len(game_teams) == 2:
                away_team = game_teams.iloc[0]
                home_team = game_teams.iloc[1]
                
                game_data = {
                    'game_id': game_id,
                    'date': pd.to_datetime(home_team['GAME_DATE']),
                    'season': season,
                    'home_team': home_team['TEAM_NAME'],
                    'away_team': away_team['TEAM_NAME'],
                    'home_score': home_team['PTS'],
                    'away_score': away_team['PTS'],
                    'home_win': 1 if home_team['PTS'] > away_team['PTS'] else 0,
                    
                    # Shooting stats
                    'home_fg_pct': home_team['FG_PCT'] if home_team['FG_PCT'] is not None else 0.45,
                    'home_3p_pct': home_team['FG3_PCT'] if home_team['FG3_PCT'] is not None else 0.35,
                    'home_ft_pct': home_team['FT_PCT'] if home_team['FT_PCT'] is not None else 0.75,
                    'away_fg_pct': away_team['FG_PCT'] if away_team['FG_PCT'] is not None else 0.45,
                    'away_3p_pct': away_team['FG3_PCT'] if away_team['FG3_PCT'] is not None else 0.35,
                    'away_ft_pct': away_team['FT_PCT'] if away_team['FT_PCT'] is not None else 0.75,
                    
                    # Counting stats
                    'home_rebounds': home_team['REB'],
                    'home_assists': home_team['AST'],
                    'home_turnovers': home_team['TOV'],
                    'home_steals': home_team['STL'],
                    'home_blocks': home_team['BLK'],
                    'away_rebounds': away_team['REB'],
                    'away_assists': away_team['AST'],
                    'away_turnovers': away_team['TOV'],
                    'away_steals': away_team['STL'],
                    'away_blocks': away_team['BLK'],
                }
                
                games_list.append(game_data)
                time.sleep(0.02)  # Rate limiting
        
        return pd.DataFrame(games_list)
    
    def _create_enhanced_synthetic_data(self, num_games, seasons):
        """Create realistic synthetic NBA data for multiple seasons"""
        np.random.seed(42)
        
        teams = [
            'Lakers', 'Warriors', 'Celtics', 'Nets', 'Heat', 'Nuggets', 
            'Bucks', 'Suns', 'Mavericks', 'Sixers', 'Clippers', 'Jazz',
            'Hawks', 'Bulls', 'Cavaliers', 'Pistons', 'Pacers', 'Magic',
            'Hornets', 'Knicks', 'Raptors', 'Wizards', 'Kings', 'Blazers',
            'Thunder', 'Timberwolves', 'Pelicans', 'Spurs', 'Rockets', 'Grizzlies'
        ]
        
        games_list = []
        games_per_season = num_games // len(seasons)
        
        for season_idx, season in enumerate(seasons):
            season_start = pd.Timestamp(f'{2019 + season_idx}-10-01')
            
            for i in range(games_per_season):
                home_team = np.random.choice(teams)
                away_team = np.random.choice([t for t in teams if t != home_team])
                
                # Realistic team strength simulation with year-over-year variation
                base_strength = np.random.normal(0, 1)
                home_strength = base_strength + np.random.normal(0, 0.3)
                away_strength = base_strength + np.random.normal(0, 0.3)
                
                # Generate correlated stats
                home_fg_pct = np.clip(0.45 + home_strength * 0.03 + np.random.normal(0, 0.02), 0.35, 0.60)
                away_fg_pct = np.clip(0.45 + away_strength * 0.03 + np.random.normal(0, 0.02), 0.35, 0.60)
                
                home_score = int(np.clip(110 + home_strength * 8 + np.random.normal(0, 12), 85, 150))
                away_score = int(np.clip(110 + away_strength * 8 + np.random.normal(0, 12), 85, 150))
                
                game_data = {
                    'game_id': f"SYN_{season}_{i:04d}",
                    'date': season_start + pd.Timedelta(days=i//4),
                    'season': season,
                    'home_team': home_team,
                    'away_team': away_team,
                    'home_score': home_score,
                    'away_score': away_score,
                    'home_win': 1 if home_score > away_score else 0,
                    
                    # Shooting percentages
                    'home_fg_pct': round(home_fg_pct, 3),
                    'home_3p_pct': round(np.clip(0.35 + home_strength * 0.02 + np.random.normal(0, 0.03), 0.20, 0.45), 3),
                    'home_ft_pct': round(np.clip(0.75 + home_strength * 0.02 + np.random.normal(0, 0.03), 0.60, 0.90), 3),
                    'away_fg_pct': round(away_fg_pct, 3),
                    'away_3p_pct': round(np.clip(0.35 + away_strength * 0.02 + np.random.normal(0, 0.03), 0.20, 0.45), 3),
                    'away_ft_pct': round(np.clip(0.75 + away_strength * 0.02 + np.random.normal(0, 0.03), 0.60, 0.90), 3),
                    
                    # Box score stats
                    'home_rebounds': int(np.clip(45 + home_strength * 3 + np.random.normal(0, 4), 35, 65)),
                    'home_assists': int(np.clip(25 + home_strength * 2 + np.random.normal(0, 3), 15, 40)),
                    'home_turnovers': int(np.clip(15 - home_strength * 1 + np.random.normal(0, 2), 8, 25)),
                    'home_steals': int(np.clip(8 + home_strength * 0.5 + np.random.normal(0, 1.5), 4, 15)),
                    'home_blocks': int(np.clip(5 + home_strength * 0.3 + np.random.normal(0, 1), 2, 10)),
                    'away_rebounds': int(np.clip(45 + away_strength * 3 + np.random.normal(0, 4), 35, 65)),
                    'away_assists': int(np.clip(25 + away_strength * 2 + np.random.normal(0, 3), 15, 40)),
                    'away_turnovers': int(np.clip(15 - away_strength * 1 + np.random.normal(0, 2), 8, 25)),
                    'away_steals': int(np.clip(8 + away_strength * 0.5 + np.random.normal(0, 1.5), 4, 15)),
                    'away_blocks': int(np.clip(5 + away_strength * 0.3 + np.random.normal(0, 1), 2, 10)),
                }
                
                games_list.append(game_data)
        
        return pd.DataFrame(games_list)

class UnifiedFeatureEngine:
    """
    Comprehensive feature engineering combining all phases
    """
    
    def __init__(self):
        self.elo_ratings = {}
        self.team_stats_cache = {}
    
    def create_all_features(self, df):
        """Create comprehensive feature set"""
        df = df.copy()
        
        # Phase 1: Basic features
        df = self._create_basic_features(df)
        
        # Phase 2: Advanced features  
        df = self._create_advanced_features(df)
        
        # Phase 3: NBA-specific features
        df = self._create_nba_features(df)
        
        return df
    
    def _create_basic_features(self, df):
        """Basic statistical features"""
        # Score differential
        df['score_diff'] = df['home_score'] - df['away_score']
        
        # Shooting differential
        df['fg_pct_diff'] = df['home_fg_pct'] - df['away_fg_pct']
        df['3p_pct_diff'] = df['home_3p_pct'] - df['away_3p_pct']
        df['ft_pct_diff'] = df['home_ft_pct'] - df['away_ft_pct']
        
        # Box score differentials
        df['rebounds_diff'] = df['home_rebounds'] - df['away_rebounds']
        df['assists_diff'] = df['home_assists'] - df['away_assists']
        df['turnovers_diff'] = df['home_turnovers'] - df['away_turnovers']
        df['steals_diff'] = df['home_steals'] - df['away_steals']
        df['blocks_diff'] = df['home_blocks'] - df['away_blocks']
        
        return df
    
    def _create_advanced_features(self, df):
        """Advanced basketball analytics"""
        # Efficiency metrics
        df['home_assist_to_ratio'] = np.where(df['home_turnovers'] > 0, 
                                            df['home_assists'] / df['home_turnovers'], 
                                            df['home_assists'])
        df['away_assist_to_ratio'] = np.where(df['away_turnovers'] > 0,
                                            df['away_assists'] / df['away_turnovers'],
                                            df['away_assists'])
        
        # Pace estimation (simplified)
        df['home_pace'] = df['home_fg_pct'] * 100 + df['home_turnovers'] + df['home_steals']
        df['away_pace'] = df['away_fg_pct'] * 100 + df['away_turnovers'] + df['away_steals']
        
        # Efficiency differentials
        df['assist_ratio_diff'] = df['home_assist_to_ratio'] - df['away_assist_to_ratio']
        df['pace_diff'] = df['home_pace'] - df['away_pace']
        
        return df
    
    def _create_nba_features(self, df):
        """NBA-specific advanced metrics"""
        # Calculate Elo ratings
        df = self._calculate_elo_ratings(df)
        
        # Rolling averages
        df = self._create_rolling_features(df)
        
        # Momentum features
        df = self._create_momentum_features(df)
        
        return df
    
    def _calculate_elo_ratings(self, df, k_factor=20, initial_rating=1500):
        """Dynamic Elo rating calculation"""
        df = df.sort_values('date').reset_index(drop=True)
        
        # Initialize ratings
        all_teams = set(df['home_team'].unique()) | set(df['away_team'].unique())
        elo_ratings = {team: initial_rating for team in all_teams}
        
        home_elo_list = []
        away_elo_list = []
        elo_diff_list = []
        
        for _, row in df.iterrows():
            home_team = row['home_team']
            away_team = row['away_team']
            
            home_elo = elo_ratings[home_team]
            away_elo = elo_ratings[away_team]
            
            home_elo_list.append(home_elo)
            away_elo_list.append(away_elo)
            elo_diff_list.append(home_elo - away_elo)
            
            # Update ratings
            home_advantage = 100
            expected_home_win = 1 / (1 + 10**((away_elo - (home_elo + home_advantage)) / 400))
            
            actual_home_win = row['home_win']
            home_change = k_factor * (actual_home_win - expected_home_win)
            
            elo_ratings[home_team] += home_change
            elo_ratings[away_team] -= home_change
        
        df['home_elo'] = home_elo_list
        df['away_elo'] = away_elo_list
        df['elo_diff'] = elo_diff_list
        
        # Store final ratings for use in analytics
        self.final_elo_ratings = elo_ratings.copy()
        
        return df
    
    def _create_rolling_features(self, df, windows=[3, 5, 10]):
        """Create rolling performance metrics"""
        df = df.sort_values(['home_team', 'date']).reset_index(drop=True)
        
        stats = ['fg_pct', '3p_pct', 'rebounds', 'assists', 'score']
        
        for window in windows:
            for stat in stats:
                if f'home_{stat}' in df.columns:
                    df[f'home_{stat}_roll{window}'] = (
                        df.groupby('home_team')[f'home_{stat}']
                        .rolling(window=window, min_periods=1)
                        .mean()
                        .reset_index(0, drop=True)
                    )
                    
                    df[f'away_{stat}_roll{window}'] = (
                        df.groupby('away_team')[f'away_{stat}']
                        .rolling(window=window, min_periods=1)
                        .mean()
                        .reset_index(0, drop=True)
                    )
        
        return df
    
    def _create_momentum_features(self, df):
        """Create team momentum indicators"""
        df = df.sort_values(['home_team', 'date']).reset_index(drop=True)
        
        # Win streaks
        df['home_win_streak'] = 0
        df['away_win_streak'] = 0
        
        for team in df['home_team'].unique():
            home_mask = df['home_team'] == team
            away_mask = df['away_team'] == team
            
            # Home win streak
            home_games = df[home_mask].copy()
            streak = 0
            for idx in home_games.index:
                if df.loc[idx, 'home_win'] == 1:
                    streak += 1
                else:
                    streak = 0
                df.loc[idx, 'home_win_streak'] = streak
            
            # Away win streak  
            away_games = df[away_mask].copy()
            streak = 0
            for idx in away_games.index:
                if df.loc[idx, 'home_win'] == 0:  # Away team won
                    streak += 1
                else:
                    streak = 0
                df.loc[idx, 'away_win_streak'] = streak
        
        # Momentum indicators
        df['home_momentum'] = (df['home_win_streak'] >= 3).astype(int)
        df['away_momentum'] = (df['away_win_streak'] >= 3).astype(int)
        df['momentum_diff'] = df['home_momentum'] - df['away_momentum']
        
        return df

class UnifiedModel:
    """
    Advanced ensemble model with fixed explainable AI
    """
    
    def __init__(self):
        self.models = {}
        self.ensemble_model = None
        self.scaler = StandardScaler()
        self.feature_names = []
        self.explainer = None
        self.X_train_sample = None  # Store for SHAP
    
    def prepare_features(self, df):
        """Select and prepare optimal feature set"""
        # Core predictive features
        core_features = [
            'elo_diff', 'fg_pct_diff', '3p_pct_diff', 'ft_pct_diff',
            'rebounds_diff', 'assists_diff', 'turnovers_diff',
            'steals_diff', 'blocks_diff', 'assist_ratio_diff',
            'momentum_diff'
        ]
        
        # Rolling features (limit to prevent overfitting)
        rolling_features = [col for col in df.columns if '_roll' in col][:10]
        
        # Combined feature set
        all_features = core_features + rolling_features
        available_features = [f for f in all_features if f in df.columns]
        
        self.feature_names = available_features
        X = df[available_features].fillna(0)
        
        # Handle infinite values
        X = X.replace([np.inf, -np.inf], 0)
        
        return X, df['home_win']
    
    def train_ensemble(self, X_train, y_train, optimize_params=True):
        """Train optimized ensemble model"""
        
        # Store training sample for SHAP (fix the dimensionality issue)
        self.X_train_sample = X_train[:100].copy()  # Store as numpy array/pandas DataFrame
        
        # Base models
        base_models = {
            'logistic': LogisticRegression(random_state=42, max_iter=2000),
            'random_forest': RandomForestClassifier(
                n_estimators=200, max_depth=10, random_state=42,
                min_samples_split=5, min_samples_leaf=2
            ),
            'xgboost': xgb.XGBClassifier(
                n_estimators=200, max_depth=6, learning_rate=0.1,
                random_state=42, eval_metric='logloss'
            ),
            'gradient_boost': GradientBoostingClassifier(
                n_estimators=150, max_depth=6, learning_rate=0.1,
                random_state=42
            )
        }
        
        if optimize_params:
            base_models = self._optimize_hyperparameters(base_models, X_train, y_train)
        
        # Train individual models
        for name, model in base_models.items():
            model.fit(X_train, y_train)
            self.models[name] = model
        
        # Create ensemble
        ensemble_estimators = [(name, model) for name, model in base_models.items()]
        self.ensemble_model = VotingClassifier(
            estimators=ensemble_estimators,
            voting='soft'
        )
        
        self.ensemble_model.fit(X_train, y_train)
        
        return self.ensemble_model
    
    def _optimize_hyperparameters(self, models, X_train, y_train):
        """Hyperparameter optimization with time series CV"""
        tscv = TimeSeriesSplit(n_splits=3)
        
        param_grids = {
            'xgboost': {
                'n_estimators': [150, 200],
                'max_depth': [4, 6, 8],
                'learning_rate': [0.1, 0.15]
            },
            'random_forest': {
                'n_estimators': [150, 200],
                'max_depth': [8, 12],
                'min_samples_split': [2, 5]
            }
        }
        
        optimized_models = {}
        
        for name, model in models.items():
            if name in param_grids:
                grid_search = GridSearchCV(
                    model, param_grids[name],
                    cv=tscv, scoring='accuracy',
                    n_jobs=-1, verbose=0
                )
                grid_search.fit(X_train, y_train)
                optimized_models[name] = grid_search.best_estimator_
            else:
                optimized_models[name] = model
        
        return optimized_models
    
    def setup_explainer(self, X_train):
        """Setup explainable AI components with proper data handling"""
        if SHAP_AVAILABLE and self.X_train_sample is not None:
            try:
                # Use TreeExplainer for tree-based models - this works better
                rf_model = self.models.get('random_forest')
                if rf_model:
                    self.explainer = shap.TreeExplainer(rf_model)
                    st.success("SHAP TreeExplainer initialized successfully")
                else:
                    # Fallback to KernelExplainer with proper data formatting
                    def model_predict(X):
                        # Ensure X is properly formatted
                        if hasattr(X, 'values'):
                            X = X.values
                        return self.ensemble_model.predict_proba(X)[:, 1]
                    
                    # Use a small background sample
                    background_sample = self.X_train_sample[:50]
                    if hasattr(background_sample, 'values'):
                        background_sample = background_sample.values
                        
                    self.explainer = shap.KernelExplainer(model_predict, background_sample)
                    st.success("SHAP KernelExplainer initialized successfully")
                    
            except Exception as e:
                st.error(f"SHAP setup failed: {e}")
                self.explainer = None
        else:
            self.explainer = None
        
        return self.explainer
    
    def predict_with_confidence(self, X_test):
        """Make predictions with confidence scores"""
        # Individual model predictions
        individual_preds = {}
        individual_probs = {}
        
        for name, model in self.models.items():
            pred = model.predict(X_test)
            prob = model.predict_proba(X_test)[:, 1]
            individual_preds[name] = pred
            individual_probs[name] = prob
        
        # Ensemble prediction
        ensemble_pred = self.ensemble_model.predict(X_test)
        ensemble_prob = self.ensemble_model.predict_proba(X_test)[:, 1]
        
        # Calculate prediction confidence
        pred_array = np.array([individual_preds[name] for name in individual_preds.keys()])
        confidence = np.mean(pred_array == ensemble_pred, axis=0)
        
        return {
            'predictions': ensemble_pred,
            'probabilities': ensemble_prob,
            'confidence': confidence,
            'individual_predictions': individual_preds,
            'individual_probabilities': individual_probs
        }
    
    def get_feature_importance(self):
        """Extract feature importance from ensemble"""
        importance_data = {}
        
        for name, model in self.models.items():
            if hasattr(model, 'feature_importances_'):
                importance_data[name] = model.feature_importances_
            elif hasattr(model, 'coef_'):
                importance_data[name] = np.abs(model.coef_[0])
        
        if importance_data:
            importance_df = pd.DataFrame(importance_data, index=self.feature_names)
            importance_df['average'] = importance_df.mean(axis=1)
            return importance_df.sort_values('average', ascending=False)
        
        return None

class UnifiedDashboard:
    """
    Complete Streamlit dashboard integrating all components
    """
    
    def __init__(self):
        self.data_collector = UnifiedDataCollector()
        self.feature_engine = UnifiedFeatureEngine()
        self.model = UnifiedModel()
        self.data = None
        self.processed_data = None
        self.trained = False
    
    def run(self):
        """Main dashboard interface"""
        st.set_page_config(
            page_title="NBA Prediction System",
            page_icon="🏀",
            layout="wide",
            initial_sidebar_state="expanded"
        )
        
        st.title("🏀 Unified NBA Game Prediction System (2019-2024)")
        st.markdown("### Advanced ML with Multi-Year Data,SHAP Analysis & Interactive Analytics")
        
        # Sidebar navigation
        st.sidebar.title("Navigation")
        page = st.sidebar.radio(
            "Select Page:",
            ["🔧 Setup & Training", "🔮 Game Prediction", "📊 Team Analytics", 
             "🧠 Model Insights", "📈 Performance Dashboard"]
        )
        
        # Initialize system
        if not self.trained:
            self._initialize_system()
        
        # Route to appropriate page
        if page == "🔧 Setup & Training":
            self._setup_page()
        elif page == "🔮 Game Prediction":
            self._prediction_page()
        elif page == "📊 Team Analytics":
            self._analytics_page()
        elif page == "🧠 Model Insights":
            self._insights_page()
        elif page == "📈 Performance Dashboard":
            self._performance_page()
    
    def _initialize_system(self):
        """Initialize the prediction system with multi-year data"""
        if 'system_initialized' not in st.session_state:
            with st.spinner("Initializing NBA Prediction System with 2019-2024 data..."):
                # Collect data from multiple seasons
                seasons = ['2019-20', '2020-21', '2021-22', '2022-23', '2023-24']
                self.data = self.data_collector.collect_data(seasons=seasons, max_games=1500)
                
                # Feature engineering
                self.processed_data = self.feature_engine.create_all_features(self.data)
                
                # Prepare for training
                X, y = self.model.prepare_features(self.processed_data)
                
                # Train-test split (chronological)
                train_size = int(0.8 * len(X))
                X_train, X_test = X.iloc[:train_size], X.iloc[train_size:]
                y_train, y_test = y.iloc[:train_size], y.iloc[train_size:]
                
                # Scale features
                X_train_scaled = self.model.scaler.fit_transform(X_train)
                X_test_scaled = self.model.scaler.transform(X_test)
                
                # Train model
                self.model.train_ensemble(X_train_scaled, y_train)
                
                # Setup explainer with proper data format
                self.model.setup_explainer(X_train_scaled)
                
                # Store in session state
                st.session_state.system_initialized = True
                st.session_state.data = self.data
                st.session_state.processed_data = self.processed_data
                st.session_state.model = self.model
                st.session_state.feature_engine = self.feature_engine
                st.session_state.X_test = X_test_scaled
                st.session_state.y_test = y_test
                
                self.trained = True
                
                st.success(f"System initialized successfully! Loaded {len(self.data)} games from 5 seasons.")
    
    def _setup_page(self):
        """System setup and configuration page"""
        st.header("🔧 System Setup & Training")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("Data Collection")
            
            # Season selection
            available_seasons = ['2019-20', '2020-21', '2021-22', '2022-23', '2023-24']
            selected_seasons = st.multiselect(
                "Select Seasons:", 
                available_seasons, 
                default=available_seasons
            )
            
            data_source = st.selectbox(
                "Data Source:",
                ["Auto (API with fallback)", "NBA API Only", "Synthetic Data"]
            )
            
            max_games = st.slider("Maximum Games per Season", 50, 500, 300)
            
            if st.button("Collect New Data"):
                if not selected_seasons:
                    st.error("Please select at least one season.")
                else:
                    with st.spinner("Collecting data..."):
                        source_map = {
                            "Auto (API with fallback)": "auto",
                            "NBA API Only": "api", 
                            "Synthetic Data": "synthetic"
                        }
                        self.data = self.data_collector.collect_data(
                            source=source_map[data_source], 
                            seasons=selected_seasons,
                            max_games=max_games
                        )
                        st.session_state.data = self.data
                        st.success(f"Collected {len(self.data)} games from {len(selected_seasons)} seasons")
        
        with col2:
            st.subheader("Model Configuration")
            optimize_params = st.checkbox("Hyperparameter Optimization", value=True)
            
            if st.button("Retrain Model"):
                if self.data is not None or 'data' in st.session_state:
                    with st.spinner("Training model..."):
                        data = self.data or st.session_state.data
                        processed_data = self.feature_engine.create_all_features(data)
                        
                        X, y = self.model.prepare_features(processed_data)
                        train_size = int(0.8 * len(X))
                        X_train = X.iloc[:train_size]
                        y_train = y.iloc[:train_size]
                        
                        X_train_scaled = self.model.scaler.fit_transform(X_train)
                        self.model.train_ensemble(X_train_scaled, y_train, optimize_params)
                        self.model.setup_explainer(X_train_scaled)
                        
                        # Update session state
                        st.session_state.processed_data = processed_data
                        st.session_state.model = self.model
                        st.session_state.feature_engine = self.feature_engine
                        
                        st.success("Model retrained successfully!")
        
        # Display current system status
        if 'data' in st.session_state:
            st.subheader("Current System Status")
            data = st.session_state.data
            
            metrics_col1, metrics_col2, metrics_col3, metrics_col4 = st.columns(4)
            
            with metrics_col1:
                st.metric("Total Games", len(data))
                
            with metrics_col2:
                seasons = data['season'].nunique()
                st.metric("Seasons", seasons)
                
            with metrics_col3:
                processed_data = st.session_state.get('processed_data', data)
                st.metric("Features Created", len(processed_data.columns))
                
            with metrics_col4:
                st.metric("Home Win Rate", f"{data['home_win'].mean():.1%}")
            
            # Data quality metrics
            st.subheader("Data Quality & Coverage")
            quality_col1, quality_col2, quality_col3 = st.columns(3)
            
            with quality_col1:
                missing_pct = (data.isnull().sum().sum() / (len(data) * len(data.columns))) * 100
                st.metric("Missing Data", f"{missing_pct:.1f}%")
            
            with quality_col2:
                date_range = f"{data['date'].min().date()} to {data['date'].max().date()}"
                st.metric("Date Range", date_range)
            
            with quality_col3:
                unique_teams = len(set(data['home_team'].unique()) | set(data['away_team'].unique()))
                st.metric("Unique Teams", unique_teams)
            
            # Season distribution
            st.subheader("Games by Season")
            season_counts = data['season'].value_counts().sort_index()
            fig = px.bar(
                x=season_counts.index,
                y=season_counts.values,
                title="Games per Season",
                labels={'x': 'Season', 'y': 'Number of Games'}
            )
            st.plotly_chart(fig, use_container_width=True)
    
    def _prediction_page(self):
        """Game prediction interface"""
        st.header("🔮 Game Prediction")
        
        if 'model' not in st.session_state:
            st.warning("Please initialize the system first from the Setup page.")
            return
        
        model = st.session_state.model
        data = st.session_state.data
        
        # Team selection
        col1, col2 = st.columns(2)
        
        teams = sorted(list(set(data['home_team'].unique()) | set(data['away_team'].unique())))
        
        with col1:
            home_team = st.selectbox("Home Team", teams)
        
        with col2:
            away_teams = [t for t in teams if t != home_team]
            away_team = st.selectbox("Away Team", away_teams)
        
        # Feature inputs
        st.subheader("Game Parameters")
        
        input_col1, input_col2, input_col3 = st.columns(3)
        
        with input_col1:
            st.write("**Shooting Stats**")
            home_fg_pct = st.slider("Home FG%", 0.30, 0.60, 0.45, 0.01)
            away_fg_pct = st.slider("Away FG%", 0.30, 0.60, 0.45, 0.01)
            home_3p_pct = st.slider("Home 3P%", 0.20, 0.50, 0.35, 0.01)
            away_3p_pct = st.slider("Away 3P%", 0.20, 0.50, 0.35, 0.01)
        
        with input_col2:
            st.write("**Box Score Stats**")
            home_rebounds = st.slider("Home Rebounds", 30, 60, 45)
            away_rebounds = st.slider("Away Rebounds", 30, 60, 45)
            home_assists = st.slider("Home Assists", 15, 35, 25)
            away_assists = st.slider("Away Assists", 15, 35, 25)
        
        with input_col3:
            st.write("**Advanced Metrics**")
            elo_diff = st.slider("Elo Difference", -300, 300, 0)
            momentum_diff = st.slider("Momentum Advantage", -1, 1, 0)
        
        # Make prediction
        if st.button("🎯 Predict Game Outcome", type="primary"):
            # Create feature vector
            features = self._create_prediction_features(
                elo_diff, home_fg_pct, away_fg_pct, home_3p_pct, away_3p_pct,
                home_rebounds, away_rebounds, home_assists, away_assists, momentum_diff
            )
            
            # Scale features
            features_scaled = model.scaler.transform([features])
            
            # Make prediction
            results = model.predict_with_confidence(features_scaled)
            
            # Display results
            self._display_prediction_results(
                home_team, away_team, results, features, model.feature_names
            )
    
    def _create_prediction_features(self, elo_diff, home_fg_pct, away_fg_pct, 
                                  home_3p_pct, away_3p_pct, home_rebounds, 
                                  away_rebounds, home_assists, away_assists, momentum_diff):
        """Create feature vector for prediction"""
        # Calculate differentials
        fg_pct_diff = home_fg_pct - away_fg_pct
        three_p_diff = home_3p_pct - away_3p_pct
        rebounds_diff = home_rebounds - away_rebounds
        assists_diff = home_assists - away_assists
        
        # Estimate other features with reasonable defaults
        ft_pct_diff = 0.0  # Assume neutral
        turnovers_diff = 0.0
        steals_diff = 0.0
        blocks_diff = 0.0
        assist_ratio_diff = 0.0
        
        features = [
            elo_diff, fg_pct_diff, three_p_diff, ft_pct_diff,
            rebounds_diff, assists_diff, turnovers_diff,
            steals_diff, blocks_diff, assist_ratio_diff, momentum_diff
        ]
        
        # Pad with zeros for any additional features
        while len(features) < len(st.session_state.model.feature_names):
            features.append(0.0)
        
        return features[:len(st.session_state.model.feature_names)]
    
    def _display_prediction_results(self, home_team, away_team, results, features, feature_names):
        """Display prediction results with visualizations"""
        st.header("🎯 Prediction Results")
        
        prediction = results['predictions'][0]
        probability = results['probabilities'][0]
        confidence = results['confidence'][0]
        
        # Main results
        result_col1, result_col2, result_col3 = st.columns(3)
        
        with result_col1:
            winner = home_team if prediction == 1 else away_team
            st.metric("Predicted Winner", winner)
        
        with result_col2:
            home_prob = probability * 100
            st.metric("Home Win Probability", f"{home_prob:.1f}%")
        
        with result_col3:
            st.metric("Prediction Confidence", f"{confidence:.1%}")
        
        # Probability visualization
        fig = go.Figure(data=[
            go.Bar(
                x=[home_team, away_team],
                y=[probability * 100, (1 - probability) * 100],
                marker_color=['#1f77b4' if prediction == 1 else '#ff7f0e',
                            '#ff7f0e' if prediction == 1 else '#1f77b4'],
                text=[f"{probability*100:.1f}%", f"{(1-probability)*100:.1f}%"],
                textposition='auto'
            )
        ])
        fig.update_layout(
            title="Win Probability Comparison",
            yaxis_title="Probability (%)",
            showlegend=False,
            height=400
        )
        st.plotly_chart(fig, use_container_width=True)
        
        # Model agreement
        st.subheader("Model Agreement")
        individual_preds = results['individual_predictions']
        
        agreement_data = []
        for model_name, pred in individual_preds.items():
            prob = results['individual_probabilities'][model_name][0]
            agreement_data.append({
                'Model': model_name.title(),
                'Prediction': home_team if pred[0] == 1 else away_team,
                'Confidence': prob * 100 if pred[0] == 1 else (1-prob) * 100
            })
        
        agreement_df = pd.DataFrame(agreement_data)
        st.dataframe(agreement_df, use_container_width=True)
    
    def _analytics_page(self):
        """Team analytics and comparison page"""
        st.header("📊 Team Analytics")
        
        if 'data' not in st.session_state:
            st.warning("Please initialize the system first.")
            return
        
        data = st.session_state.data
        feature_engine = st.session_state.get('feature_engine', self.feature_engine)
        
        # Team selection for comparison
        all_teams = sorted(list(set(data['home_team'].unique()) | set(data['away_team'].unique())))
        selected_teams = st.multiselect("Select teams to analyze:", all_teams, default=all_teams[:6])
        
        if not selected_teams:
            st.warning("Please select at least one team.")
            return
        
        # Season filter
        available_seasons = sorted(data['season'].unique())
        selected_seasons = st.multiselect("Filter by seasons:", available_seasons, default=available_seasons)
        
        if selected_seasons:
            filtered_data = data[data['season'].isin(selected_seasons)]
        else:
            filtered_data = data
        
        # Create team statistics with proper Elo handling
        team_stats = self._calculate_team_stats(filtered_data, selected_teams, feature_engine)
        
        # Display team comparison table
        st.subheader("Team Statistics Comparison")
        st.dataframe(team_stats.round(3), use_container_width=True)
        
        # Team performance visualization
        self._create_team_visualizations(team_stats, selected_teams)
        
        # Team clustering analysis
        self._team_clustering_analysis(filtered_data)
    
    def _calculate_team_stats(self, data, teams, feature_engine):
        """Calculate comprehensive team statistics with proper Elo handling"""
        team_stats = []
        
        # Get Elo ratings if available
        elo_ratings = getattr(feature_engine, 'final_elo_ratings', {})
        
        for team in teams:
            # Home games
            home_games = data[data['home_team'] == team]
            # Away games
            away_games = data[data['away_team'] == team]
            
            # Combined statistics
            total_games = len(home_games) + len(away_games)
            if total_games == 0:
                continue
                
            total_wins = home_games['home_win'].sum() + (len(away_games) - away_games['home_win'].sum())
            
            # Get current Elo rating
            current_elo = elo_ratings.get(team, 1500)
            
            # Calculate averages safely
            home_scores = home_games['home_score'] if len(home_games) > 0 else pd.Series([110])
            away_scores = away_games['away_score'] if len(away_games) > 0 else pd.Series([110])
            
            stats = {
                'Team': team,
                'Games': total_games,
                'Win_Rate': total_wins / total_games,
                'Avg_Score': (home_scores.mean() + away_scores.mean()) / 2,
                'FG_Pct': (home_games['home_fg_pct'].mean() + away_games['away_fg_pct'].mean()) / 2 if total_games > 0 else 0.45,
                'Three_P_Pct': (home_games['home_3p_pct'].mean() + away_games['away_3p_pct'].mean()) / 2 if total_games > 0 else 0.35,
                'Rebounds': (home_games['home_rebounds'].mean() + away_games['away_rebounds'].mean()) / 2 if total_games > 0 else 45,
                'Assists': (home_games['home_assists'].mean() + away_games['away_assists'].mean()) / 2 if total_games > 0 else 25,
                'Current_Elo': current_elo
            }
            
            team_stats.append(stats)
        
        return pd.DataFrame(team_stats).set_index('Team')
    
    def _create_team_visualizations(self, team_stats, selected_teams):
        """Create team comparison visualizations"""
        st.subheader("Team Performance Visualizations")
        
        viz_col1, viz_col2 = st.columns(2)
        
        with viz_col1:
            # Win rate comparison
            fig = px.bar(
                x=team_stats.index,
                y=team_stats['Win_Rate'],
                title="Win Rate Comparison",
                labels={'x': 'Team', 'y': 'Win Rate'}
            )
            fig.update_layout(height=400, xaxis_tickangle=-45)
            st.plotly_chart(fig, use_container_width=True)
        
        with viz_col2:
            # Elo ratings
            fig = px.bar(
                x=team_stats.index,
                y=team_stats['Current_Elo'],
                title="Current Elo Ratings",
                labels={'x': 'Team', 'y': 'Elo Rating'}
            )
            fig.update_layout(height=400, xaxis_tickangle=-45)
            st.plotly_chart(fig, use_container_width=True)
        
        # Radar chart for selected teams (limit for readability)
        if len(selected_teams) <= 8:
            st.subheader("Team Performance Radar Chart")
            self._create_radar_chart(team_stats, selected_teams)
    
    def _create_radar_chart(self, team_stats, teams):
        """Create radar chart for team comparison"""
        categories = ['Win_Rate', 'FG_Pct', 'Three_P_Pct', 'Rebounds', 'Assists']
        
        fig = go.Figure()
        
        colors = px.colors.qualitative.Set1
        
        for i, team in enumerate(teams):
            if team in team_stats.index:
                values = []
                for cat in categories:
                    if cat == 'Win_Rate':
                        values.append(team_stats.loc[team, cat])
                    elif cat in ['FG_Pct', 'Three_P_Pct']:
                        values.append(team_stats.loc[team, cat])
                    else:
                        # Normalize other stats (0-1 scale)
                        max_val = team_stats[cat].max()
                        min_val = team_stats[cat].min()
                        if max_val != min_val:
                            norm_val = (team_stats.loc[team, cat] - min_val) / (max_val - min_val)
                        else:
                            norm_val = 0.5
                        values.append(norm_val)
                
                fig.add_trace(go.Scatterpolar(
                    r=values,
                    theta=categories,
                    fill='toself',
                    name=team,
                    line_color=colors[i % len(colors)]
                ))
        
        fig.update_layout(
            polar=dict(radialaxis=dict(visible=True, range=[0, 1])),
            title="Team Performance Comparison (Normalized)",
            height=500
        )
        
        st.plotly_chart(fig, use_container_width=True)
    
    def _team_clustering_analysis(self, data):
        """Perform team clustering analysis"""
        st.subheader("Team Playing Style Analysis")
        
        # Create team profiles for clustering
        teams = sorted(list(set(data['home_team'].unique()) | set(data['away_team'].unique())))
        team_profiles = []
        
        for team in teams:
            home_games = data[data['home_team'] == team]
            away_games = data[data['away_team'] == team]
            
            if len(home_games) > 0 and len(away_games) > 0:
                # Calculate pace safely
                home_pace = home_games['home_fg_pct'].mean() * 100 + home_games['home_turnovers'].mean() + home_games['home_steals'].mean()
                away_pace = away_games['away_fg_pct'].mean() * 100 + away_games['away_turnovers'].mean() + away_games['away_steals'].mean()
                
                profile = {
                    'team': team,
                    'pace': (home_pace + away_pace) / 2,
                    'fg_pct': (home_games['home_fg_pct'].mean() + away_games['away_fg_pct'].mean()) / 2,
                    '3p_rate': (home_games['home_3p_pct'].mean() + away_games['away_3p_pct'].mean()) / 2,
                    'rebounds': (home_games['home_rebounds'].mean() + away_games['away_rebounds'].mean()) / 2,
                    'assists': (home_games['home_assists'].mean() + away_games['away_assists'].mean()) / 2,
                }
                team_profiles.append(profile)
        
        if len(team_profiles) < 4:
            st.warning("Not enough teams for clustering analysis.")
            return
        
        profiles_df = pd.DataFrame(team_profiles).set_index('team')
        
        # Perform clustering
        scaler = StandardScaler()
        scaled_features = scaler.fit_transform(profiles_df)
        
        n_clusters = min(4, len(team_profiles) // 3)
        kmeans = KMeans(n_clusters=n_clusters, random_state=42)
        clusters = kmeans.fit_predict(scaled_features)
        
        profiles_df['cluster'] = clusters
        
        # Visualize clusters with PCA
        pca = PCA(n_components=2)
        pca_features = pca.fit_transform(scaled_features)
        
        fig = px.scatter(
            x=pca_features[:, 0],
            y=pca_features[:, 1],
            color=clusters.astype(str),
            text=profiles_df.index,
            title="Team Playing Style Clusters",
            labels={'x': f'PC1 ({pca.explained_variance_ratio_[0]:.1%})',
                   'y': f'PC2 ({pca.explained_variance_ratio_[1]:.1%})'}
        )
        fig.update_traces(textposition="top center")
        fig.update_layout(height=500)
        
        st.plotly_chart(fig, use_container_width=True)
        
        # Cluster characteristics
        st.subheader("Cluster Characteristics")
        cluster_summary = profiles_df.drop('cluster', axis=1).groupby(profiles_df['cluster']).mean().round(3)
        st.dataframe(cluster_summary, use_container_width=True)
    
    def _insights_page(self):
        """Model insights and explainable AI page with fixed SHAP"""
        st.header("🧠 Model Insights")
        
        if 'model' not in st.session_state:
            st.warning("Please initialize the system first.")
            return
        
        model = st.session_state.model
        X_test = st.session_state.X_test
        y_test = st.session_state.y_test
        
        # Model performance metrics
        st.subheader("Model Performance")
        
        results = model.predict_with_confidence(X_test)
        accuracy = accuracy_score(y_test, results['predictions'])
        
        perf_col1, perf_col2, perf_col3, perf_col4 = st.columns(4)
        
        with perf_col1:
            st.metric("Overall Accuracy", f"{accuracy:.1%}")
        
        with perf_col2:
            avg_confidence = results['confidence'].mean()
            st.metric("Average Confidence", f"{avg_confidence:.1%}")
        
        with perf_col3:
            high_conf_mask = results['confidence'] > 0.8
            if sum(high_conf_mask) > 0:
                high_conf_acc = accuracy_score(
                    y_test[high_conf_mask],
                    results['predictions'][high_conf_mask]
                )
            else:
                high_conf_acc = 0
            st.metric("High Confidence Accuracy", f"{high_conf_acc:.1%}")
        
        with perf_col4:
            try:
                auc_score = roc_auc_score(y_test, results['probabilities'])
                st.metric("AUC Score", f"{auc_score:.3f}")
            except:
                st.metric("AUC Score", "N/A")
        
        # Feature importance
        st.subheader("Feature Importance Analysis")
        
        importance_df = model.get_feature_importance()
        
        if importance_df is not None:
            top_features = importance_df.head(15)
            
            fig = px.bar(
                x=top_features['average'],
                y=top_features.index,
                orientation='h',
                title="Top 15 Feature Importance",
                labels={'x': 'Importance Score', 'y': 'Features'}
            )
            fig.update_layout(height=600)
            st.plotly_chart(fig, use_container_width=True)
            
            # Feature importance table
            st.subheader("Detailed Feature Importance")
            st.dataframe(importance_df.round(4), use_container_width=True)
        
        # Model comparison
        st.subheader("Individual Model Performance")
        
        model_performance = []
        for name, pred in results['individual_predictions'].items():
            acc = accuracy_score(y_test, pred)
            model_performance.append({'Model': name.title(), 'Accuracy': acc})
        
        # Add ensemble
        model_performance.append({'Model': 'Ensemble', 'Accuracy': accuracy})
        
        perf_df = pd.DataFrame(model_performance).sort_values('Accuracy', ascending=False)
        
        fig = px.bar(
            perf_df,
            x='Model',
            y='Accuracy',
            title="Model Performance Comparison"
        )
        fig.update_layout(height=400)
        st.plotly_chart(fig, use_container_width=True)
        
        # Fixed Explainable AI section
        if model.explainer and SHAP_AVAILABLE:
            st.subheader("Explainable AI Analysis (SHAP)")
            
            if st.button("Generate SHAP Analysis"):
                with st.spinner("Generating SHAP explanations..."):
                    try:
                        # Use a small sample to avoid memory issues
                        sample_size = min(50, len(X_test))
                        X_sample = X_test[:sample_size]
                        
                        # Ensure proper format for SHAP
                        if hasattr(X_sample, 'values'):
                            X_sample_values = X_sample.values
                        else:
                            X_sample_values = X_sample
                        
                        # Calculate SHAP values
                        shap_values = model.explainer.shap_values(X_sample_values)
                        
                        # Handle different SHAP value formats
                        if isinstance(shap_values, list):
                            shap_values = shap_values[1] if len(shap_values) > 1 else shap_values[0]
                        
                        # Ensure shap_values is 2D
                        if len(shap_values.shape) == 1:
                            shap_values = shap_values.reshape(1, -1)
                        
                        # Feature importance from SHAP
                        mean_shap = np.abs(shap_values).mean(axis=0)
                        
                        # Ensure we have the right number of features
                        n_features = min(len(mean_shap), len(model.feature_names))
                        
                        shap_importance = pd.DataFrame({
                            'feature': model.feature_names[:n_features],
                            'importance': mean_shap[:n_features]
                        }).sort_values('importance', ascending=False)
                        
                        st.subheader("SHAP Feature Importance")
                        fig = px.bar(
                            shap_importance.head(10),
                            x='importance',
                            y='feature',
                            orientation='h',
                            title="Top 10 Features by SHAP Values"
                        )
                        st.plotly_chart(fig, use_container_width=True)
                        
                        # Display SHAP values table
                        st.subheader("SHAP Values Summary")
                        st.dataframe(shap_importance.round(4), use_container_width=True)
                        
                        st.success("SHAP analysis completed successfully!")
                        
                    except Exception as e:
                        st.error(f"SHAP analysis failed: {str(e)}")
                        st.info("This might be due to data format issues. The model predictions still work correctly.")
    
    def _performance_page(self):
        """Performance dashboard with comprehensive metrics"""
        st.header("📈 Performance Dashboard")
        
        if 'model' not in st.session_state:
            st.warning("Please initialize the system first.")
            return
        
        model = st.session_state.model
        data = st.session_state.data
        X_test = st.session_state.X_test
        y_test = st.session_state.y_test
        
        # Get predictions
        results = model.predict_with_confidence(X_test)
        
        # Performance over time
        st.subheader("Performance Analysis")
        
        # Create time-based performance analysis
        test_data = data.iloc[len(data) - len(X_test):].copy()
        test_data['predicted'] = results['predictions']
        test_data['correct'] = test_data['predicted'] == test_data['home_win']
        test_data['confidence'] = results['confidence']
        
        # Time series of accuracy
        test_data['date'] = pd.to_datetime(test_data['date'])
        test_data = test_data.sort_values('date')
        
        # Rolling accuracy
        window = 10
        test_data['rolling_accuracy'] = test_data['correct'].rolling(window=window, min_periods=1).mean()
        
        fig = px.line(
            test_data,
            x='date',
            y='rolling_accuracy',
            title=f"Rolling Accuracy (Window: {window} games)",
            labels={'rolling_accuracy': 'Accuracy', 'date': 'Date'}
        )
        fig.update_layout(height=400)
        st.plotly_chart(fig, use_container_width=True)
        
        # Confidence vs Accuracy analysis
        st.subheader("Confidence vs Accuracy Analysis")
        
        # Bin by confidence levels
        confidence_bins = [0, 0.6, 0.8, 1.0]
        test_data['confidence_bin'] = pd.cut(test_data['confidence'], bins=confidence_bins, 
                                           labels=['Low', 'Medium', 'High'])
        
        confidence_analysis = test_data.groupby('confidence_bin').agg({
            'correct': ['mean', 'count']
        }).round(3)
        confidence_analysis.columns = ['Accuracy', 'Count']
        
        st.dataframe(confidence_analysis, use_container_width=True)
        
        # Prediction distribution
        st.subheader("Prediction Distribution")
        
        pred_col1, pred_col2 = st.columns(2)
        
        with pred_col1:
            # Confidence distribution
            fig = px.histogram(
                test_data,
                x='confidence',
                title="Confidence Score Distribution",
                nbins=20
            )
            fig.update_layout(height=400)
            st.plotly_chart(fig, use_container_width=True)
        
        with pred_col2:
            # Probability distribution
            fig = px.histogram(
                results['probabilities'],
                title="Prediction Probability Distribution",
                nbins=20
            )
            fig.update_layout(height=400)
            st.plotly_chart(fig, use_container_width=True)
        
        # Error analysis
        st.subheader("Error Analysis")
        
        errors = test_data[test_data['correct'] == False]
        
        if len(errors) > 0:
            st.write(f"**Total Errors:** {len(errors)} out of {len(test_data)} predictions ({len(errors)/len(test_data):.1%})")
            
            error_col1, error_col2 = st.columns(2)
            
            with error_col1:
                # Error confidence distribution
                fig = px.histogram(
                    errors,
                    x='confidence',
                    title="Error Confidence Distribution",
                    nbins=10
                )
                st.plotly_chart(fig, use_container_width=True)
            
            with error_col2:
                # Errors by team
                error_teams = pd.concat([
                    errors.groupby('home_team').size(),
                    errors.groupby('away_team').size()
                ]).groupby(level=0).sum().sort_values(ascending=False).head(10)
                
                fig = px.bar(
                    x=error_teams.index,
                    y=error_teams.values,
                    title="Errors by Team (Top 10)"
                )
                fig.update_layout(xaxis_tickangle=-45)
                st.plotly_chart(fig, use_container_width=True)
        
        # Season-wise performance
        st.subheader("Performance by Season")
        
        if 'season' in test_data.columns:
            season_performance = test_data.groupby('season').agg({
                'correct': ['mean', 'count'],
                'confidence': 'mean'
            }).round(3)
            season_performance.columns = ['Accuracy', 'Games', 'Avg_Confidence']
            
            # Season performance chart
            fig = px.bar(
                x=season_performance.index,
                y=season_performance['Accuracy'],
                title="Accuracy by Season",
                labels={'x': 'Season', 'y': 'Accuracy'}
            )
            fig.update_layout(height=400)
            st.plotly_chart(fig, use_container_width=True)
            
            st.dataframe(season_performance, use_container_width=True)

def main():
    """Main application entry point"""
    dashboard = UnifiedDashboard()
    dashboard.run()

if __name__ == "__main__":
    main()