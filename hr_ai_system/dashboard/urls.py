from django.urls import path
from . import views

urlpatterns = [
    path('login/', views.login_view, name='login'),
    path('', views.dashboard_view, name='dashboard'),
    path('profile/', views.profile_view, name='profile'),
    path('prediction/', views.prediction_view, name='prediction'),
    path('predict-api/', views.predict_api, name='predict_api'), 
]
