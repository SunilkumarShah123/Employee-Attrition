from django.shortcuts import render
from django.http import JsonResponse
from .models import Employee
from django.db.models import Avg, Count, Q
import json
import os
import joblib
import numpy as np
import pandas as pd


# ================= ML MODEL (lazy load) =================
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH = os.path.join(BASE_DIR, 'dashboard', 'ml', 'attrition_model.pkl')
_model = None

def _get_model():
    global _model
    if _model is None:
        _model = joblib.load(MODEL_PATH)
    return _model

# Feature order must match training: numeric cols then one-hot dept_* (after get_dummies)
FEATURE_NAMES = [
    'satisfaction_level', 'last_evaluation', 'number_project', 'average_montly_hours',
    'time_spend_company', 'Work_accident', 'promotion_last_5years', 'salary',
    'dept_IT', 'dept_RandD', 'dept_accounting', 'dept_hr', 'dept_management',
    'dept_marketing', 'dept_product_mng', 'dept_sales', 'dept_support', 'dept_technical'
]
DEPT_TO_ONEHOT = {
    'IT': 'dept_IT', 'R&D': 'dept_RandD', 'Accounting': 'dept_accounting', 'HR': 'dept_hr',
    'Management': 'dept_management', 'Marketing': 'dept_marketing', 'Product Mng': 'dept_product_mng',
    'Sales': 'dept_sales', 'Support': 'dept_support', 'Technical': 'dept_technical'
}
SALARY_MAP = {'Low': 0, 'Medium': 1, 'High': 2}


# ================= LOGIN =================
def login_view(request):
    return render(request, "user_login.html")


# ================= DASHBOARD =================
def dashboard_view(request):
    employees = Employee.objects.all()

    total = employees.count()
    left_count = employees.filter(left=True).count()
    active = total - left_count
    attrition_rate = round((left_count / total) * 100, 2) if total else 0

    avg_satisfaction = employees.aggregate(Avg('satisfaction_level'))['satisfaction_level__avg'] or 0
    avg_hours = employees.aggregate(Avg('average_monthly_hours'))['average_monthly_hours__avg'] or 0

    dept = employees.values('department').annotate(left=Count('id', filter=Q(left=True))).order_by('-left')
    dept_labels = [d['department'] for d in dept]
    dept_left = [d['left'] for d in dept]

    salary = employees.values('salary').annotate(count=Count('id'))
    salary_labels = [s['salary'] for s in salary]
    salary_counts = [s['count'] for s in salary]

    projects = employees.values('number_project').annotate(left=Count('id', filter=Q(left=True))).order_by('number_project')
    proj_labels = [p['number_project'] for p in projects]
    proj_left = [p['left'] for p in projects]

    high = employees.filter(Q(satisfaction_level__lt=0.4) & Q(average_monthly_hours__gt=220))
    medium = employees.filter(Q(satisfaction_level__gte=0.4, satisfaction_level__lt=0.6)).exclude(id__in=high)
    low = employees.exclude(id__in=high).exclude(id__in=medium)

    risk_counts = [low.count(), medium.count(), high.count()]
    risk_employees = list(high[:5]) + list(medium[:5]) + list(low[:5])

    leavers = employees.filter(left=True)
    sat_score = (leavers.aggregate(Avg('satisfaction_level'))['satisfaction_level__avg'] or 0) * 100
    hrs_score = ((leavers.aggregate(Avg('average_monthly_hours'))['average_monthly_hours__avg'] or 0) / 300) * 100
    proj_score = ((leavers.aggregate(Avg('number_project'))['number_project__avg'] or 0) / 10) * 100
    ten_score = ((leavers.aggregate(Avg('time_spend_company'))['time_spend_company__avg'] or 0) / 10) * 100

    factor_labels = ["Satisfaction Risk", "Overwork", "Project Load", "Tenure Risk"]
    factor_values = [round(sat_score,1), round(hrs_score,1), round(proj_score,1), round(ten_score,1)]

    context = {
        'total': total,
        'active': active,
        'left': left_count,
        'rate': attrition_rate,
        'avg_satisfaction': round(avg_satisfaction,2),
        'avg_hours': round(avg_hours,1),
        'dept_labels': json.dumps(dept_labels),
        'dept_left': json.dumps(dept_left),
        'salary_labels': json.dumps(salary_labels),
        'salary_counts': json.dumps(salary_counts),
        'proj_labels': json.dumps(proj_labels),
        'proj_left': json.dumps(proj_left),
        'risk_counts': json.dumps(risk_counts),
        'risk_employees': risk_employees,
        'factor_labels': json.dumps(factor_labels),
        'factor_values': json.dumps(factor_values),
    }

    return render(request, "dashboard.html", context)


# ================= PROFILE =================
def profile_view(request):
    return render(request, "profile.html")


# ================= PREDICTION PAGE =================
def prediction_view(request):
    return render(request, "predict.html")


# ================= AI PREDICTION API =================
def predict_api(request):
    if request.method != "POST":
        return JsonResponse({"error": "Method not allowed"}, status=405)

    try:
        data = request.POST

        def parse_float(val, default=0.0):
            if val is None or str(val).strip() == '':
                return default
            try:
                return float(val)
            except (ValueError, TypeError):
                return default

        def parse_int(val, default=0):
            if val is None or str(val).strip() == '':
                return default
            try:
                return int(float(val))
            except (ValueError, TypeError):
                return default

        satisfaction = parse_float(data.get('satisfaction'), 0.5)
        evaluation = parse_float(data.get('evaluation'), 0.5)
        projects = parse_int(data.get('projects'), 3)
        hours = parse_int(data.get('hours'), 200)
        years = parse_int(data.get('years'), 3)
        accident = 1 if data.get('accident') == "Yes" else 0
        promotion = 1 if data.get('promotion') == "Yes" else 0
        dept_raw = (data.get('department') or '').strip() or 'Sales'
        salary = SALARY_MAP.get((data.get('salary') or '').strip() or 'Medium', 1)

        # Build feature row: 8 numeric + 10 one-hot dept (match notebook get_dummies)
        numeric = [satisfaction, evaluation, projects, hours, years, accident, promotion, salary]
        onehot = [1 if DEPT_TO_ONEHOT.get(dept_raw) == col else 0 for col in FEATURE_NAMES[8:]]
        feature_row = numeric + onehot
        X = pd.DataFrame([feature_row], columns=FEATURE_NAMES)

        model = _get_model()
        pred = model.predict(X)[0]
        if hasattr(model, 'predict_proba'):
            proba = model.predict_proba(X)[0][1]
        else:
            proba = float(pred)

        if proba < 0.35:
            level = "Low"
            message = "Employee likely to stay."
        elif proba < 0.65:
            level = "Medium"
            message = "Monitor engagement level."
        else:
            level = "High"
            message = "High chance of attrition. HR action needed."

        return JsonResponse({
            "risk": level,
            "probability": round(proba * 100, 2),
            "message": message
        })
    except FileNotFoundError:
        return JsonResponse({"error": "Model not found. Please train and save the model first."}, status=503)
    except (ValueError, TypeError) as e:
        return JsonResponse({"error": "Invalid input. Check all fields."}, status=400)
    except Exception as e:
        return JsonResponse({"error": "Prediction failed. Please try again."}, status=500)
