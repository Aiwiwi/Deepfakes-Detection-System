import matplotlib.pyplot as plt 

import torch
import torch.nn as nn


cpu = torch.device('cpu')
device = torch.device('cuda')

torch.random.seed=0

def toBinary(x):
    if(x[0]>x[1]):
        return [1., 0.]#real
    elif(x[0]<=x[1]):
        return [0., 1.]#fake
    return [0., 0.]
    
    
def areListsEquals(list1, list2):
    if len(list1)==len(list2):
        isEqual = True
        for i in range(len(list1)):
            if list1[i] != list2[i]:
                isEqual = False
        return isEqual
    else:
        print("Error ^_^ lists must have the same amount of elements")
        return False

def test_net(network,test_set,test_targ):
    network.eval()
    accuracy, avg_loss = 0,0
    le = len(test_set)
    for i in range(le):
        data, target = test_set[i],test_targ[i]
        net.optim.zero_grad()
        output = net.forward(data.unsqueeze(0).unsqueeze(0))
        loss = net.criterion(output,target)
        
        
        avg_loss+= loss.item()
        pred = toBinary(output.squeeze(0).tolist())
        if areListsEquals(pred,target.tolist()):
            accuracy += 1
    accuracy /= le
    avg_loss /= le
    return accuracy, avg_loss
        

class Network(nn.Module):
    def __init__(self,lr,C=torch.Tensor([1.0,1.0]), dropout=0.3):
        super(Network, self).__init__()
        self.conv1 = nn.Conv2d(1,32,kernel_size=7,stride=2,padding=3)
        self.bnorm1 = nn.BatchNorm2d(32)

        self.conv2 = nn.Conv2d(32,64,kernel_size=5,stride=2,padding=2)
        self.bnorm2 = nn.BatchNorm2d(64)

        self.conv3 = nn.Conv2d(64,128,kernel_size=3, stride=1,padding=1)
        self.bnorm3 = nn.BatchNorm2d(128)
        
        
        self.global_avg_pool = nn.AdaptiveAvgPool2d((4,4))

        
        self.fc1 = nn.Linear(128*4*4,2048)
        self.fc2 = nn.Linear(2048,256)
        self.fc3 = nn.Linear(256,2)

        
        self.dp = nn.Dropout(dropout)
        self.input_norm = nn.LayerNorm([1,1,1025,94])
            
        self.softmax = nn.Softmax(dim=0)
        
        self.criterion = nn.BCEWithLogitsLoss(pos_weight=C)
        self.optim = torch.optim.Adam(self.parameters(),lr)
        self.to(device)
    
    def forward(self, x):
        x = self.conv1(x)
        x = torch.relu(self.bnorm1(x))
        x = self.conv2(x)
        x = torch.relu(self.bnorm2(x))
        x = self.conv3(x)
        x = torch.relu(self.bnorm3(x))
        x = self.global_avg_pool(x)
        x = x.view(x.size(0),-1)
        x = torch.relu(self.dp(self.fc1(x)))
        x = torch.relu(self.dp(self.fc2(x)))
        x = self.fc3(x)
        return x.squeeze()
            
    
    def predict(self, audio):
        output = self.forward(audio.unsqueeze(0).unsqueeze(0))
        guess = toBinary(output.squeeze(0).tolist())
        return guess


if __name__=="__main__":
    from itw_for_cnn_w_1_sample import inTheWild,device

    train_dataset, train_targets = [],[]
    train_real, train_fake = 0,0

    test_dataset, test_targets = [],[]
    test_real, test_fake = 0,0
    for i in range(len(inTheWild)):
        data, targ = inTheWild[i]
        if i < 2000:
            test_dataset.append(data)
            test_targets.append(targ)

            if areListsEquals(targ,[1.,0.]):
                test_real+=1
            else:
                test_fake+=1
        else:
            train_dataset.append(data)
            train_targets.append(targ)

            if areListsEquals(targ,[1.,0.]):
                train_real+=1
            else:
                train_fake+=1


    print(f'train fake {train_fake} real - {train_real} \n test fake {test_fake} test real - {test_real}')


    num_classees = [train_real,train_fake]
    max = max(num_classees)
    class_weights = torch.tensor([max / c for c in num_classees],dtype=torch.float).to(device)


    net = Network(0.0001,class_weights,0.3)
    
    
    epochs = 15
    train_accuracies, test_accuracies = [], []
    train_losses, test_losses = [], []
    for e in range(1,epochs+1):
        net.train()
        avg_loss = 0
        accuracy = 0
        LENGTH = len(train_dataset)
        for i in range(LENGTH):
            data,target = train_dataset[i], train_targets[i]
            
            net.optim.zero_grad()
            output = net.forward(data.unsqueeze(0).unsqueeze(0))
            loss = net.criterion(output,target)
            loss.backward()
            
            torch.nn.utils.clip_grad_norm_(net.parameters(), max_norm=1.0)
            
            net.optim.step()
            
            avg_loss+= loss.item()
            pred = toBinary(output.squeeze(0).tolist())
            if areListsEquals(pred,target.tolist()):
                accuracy += 1
                
        avg_loss/=LENGTH
        accuracy /= LENGTH
        
        train_losses.append(avg_loss)
        train_accuracies.append(accuracy)
        
        test_acc, test_loss = test_net(network=net,test_set=test_dataset,test_targ=test_targets)
        test_accuracies.append(test_acc)
        test_losses.append(test_loss)
        
        print('='*100)
        print(f'Эпоха {e} завершена с ТОЧНОСТЬЮ {test_acc} и ПОТЕРЕЙ {test_loss} на ТЕСТОВОМ наборе \n и ТОЧНОСТЬЮ {accuracy} ПОТЕРЕЙ {avg_loss} на ОБУЧАЮЩЕМ наборе')
        print("="*100)
            
    
    
    torch.save(net.state_dict(),'audio_with_sm.pth')    
    
    plt.figure()
    
    plt.plot(range(len(train_losses)), train_losses, 'ro-', label='Потери на обучающем датасете')
    plt.plot(range(len(test_losses)), test_losses, 'go-', label='Потери на тестовом датасете')
    plt.legend()
    plt.title('Потери')
    plt.ylabel('Потеря')
    plt.xlabel('Эпохи')
    plt.show()
    
    
    plt.plot(range(len(train_accuracies)), train_accuracies, 'ro-', label='Потери на обучающем датасете')
    plt.plot(range(len(test_accuracies)), test_accuracies, 'go-', label='Потери на тестовом датасете')
    plt.title('Точность')
    plt.ylabel('Точность')
    plt.xlabel('Эпохи')
    plt.show()