from django.shortcuts import render


def home(request):
    return render(request, 'stroke_predict.html')
