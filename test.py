
import numpy as np
import glob
import torch
import matplotlib.pyplot as plt

from CNN import Network, test_net, test_dataset, test_targets, areListsEquals,toBinary


real_count = 1280
fake_count = 720

model = Network(lr=0.05,dropout=0.0)
state_dict = torch.load(f='audio.pth')
model.load_state_dict(state_dict)



def metrics(test_dataset, test_targets):
    Length = len(test_dataset)
    TP = 0
    TN = 0
    FP = 0
    FN = 0

    for i in range(Length):
        x,y = test_dataset[i], test_targets[i]
        prediction = model.predict(x.unsqueeze(0).unsqueeze(0))

        if areListsEquals(prediction,y) and areListsEquals(prediction,[1.0,0.0]): #модель угадала ряльную запись
            TP += 1
        elif areListsEquals(prediction,y) and areListsEquals(prediction,[0.0,1.0]): #модель угадала фейк
            TN += 1
        elif not areListsEquals(prediction,y) and areListsEquals(prediction, [1.0,0.0]): #Модель подумала что это рял а это фейк
            FP += 1
        elif not areListsEquals(prediction,y) and areListsEquals(prediction, [0.0,1.0]): #модель подумала что фейк а это рял
            FN += 1
    return TP,TN,FP,FN

TP,TN,FP,FN = metrics(test_dataset, test_targets)        
print(f'TP-{TP} TN-{TN} FP-{FP} FN-{FN}')
accuracy = (TN+TP)/(TP+TN+FP+FN)
recall = TP/(TP+FN)
precision = TP/(TP+FP)
f1_score = 2*precision*recall/(precision+recall)

print('@'*100)
print(f'Accuracy-{accuracy}\nRecall-{recall}\nPrecision-{precision}\nF1_score-{f1_score}')
print('@'*100)



def plot_confusion_matrix_from_metrics(TP, FP, TN, FN, 
                               classes=['Fake', 'Real'], 
                               normalize=False, 
                               title='Матрица ошибок'):

    cm = np.array([[TP, FP], 
                   [FN, TN]])
    
    if normalize:
        cm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
    
    fig, ax = plt.subplots()
    im = ax.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
    ax.figure.colorbar(im, ax=ax)
    
    ax.set(xticks=np.arange(cm.shape[1]),
           yticks=np.arange(cm.shape[0]),
           xticklabels=['Реальная запись', 'Дипфейк'], 
           yticklabels=['Реальная запись', 'Дипфейк'],
           xlabel='Истинный     класс',
           ylabel='Предсказанный класс',
           title=title)
    
    plt.setp(ax.get_xticklabels())
    
    fmt = '.2f' if normalize else 'd'
    thresh = cm.max() / 2.
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, format(cm[i, j], fmt),
                   ha='center', va='center',
                   color='white' if cm[i, j] > thresh else 'black',
                   fontsize=19, fontweight='bold')
    
    plt.tight_layout()
    plt.show()
    


plot_confusion_matrix_from_metrics(TP,FP,TN,FN,classes=["Дипфейк","Реальная запись"])