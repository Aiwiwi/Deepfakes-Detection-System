import torch
import torch.nn as nn
from videodataset import VideoDataset
import matplotlib.pyplot as plt
import numpy as np

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


class RCNN(nn.Module):
    def __init__(self, hidden_size, output_size, lr):
        super().__init__()
        
        self.overlapping_pool = nn.MaxPool2d(kernel_size=3,stride=2)
        self.conv_block1 = nn.Sequential(
            nn.Conv2d(3, 96, kernel_size=11, stride=4),
            nn.BatchNorm2d(96),
            nn.ReLU()    
        )
        
        self.conv_block2 = nn.Sequential(
            nn.Conv2d(96,256,kernel_size=5, padding=2),
            nn.BatchNorm2d(256),
            nn.ReLU(),
        )

        self.conv_block3 = nn.Sequential(
            nn.Conv2d(256,384, kernel_size=3, stride=1, padding=1), 
            nn.BatchNorm2d(384),
            nn.ReLU()
        )

        self.conv_block4 = nn.Sequential(
            nn.Conv2d(384,384, kernel_size=3, padding=1), 
            nn.BatchNorm2d(384),
            nn.ReLU()
        )
        
        self.conv_block5 = nn.Sequential(
            nn.Conv2d(384,256, kernel_size=3, padding=1), 
            nn.BatchNorm2d(256),
            nn.ReLU()
        )
        
        
        self.size_after_conv = 9216
        self.hidden_size = hidden_size
        self.dropout = nn.Dropout(0.5)
        
        self.lstm_cell = nn.LSTMCell(9216,self.hidden_size)
        
        self.classifier = nn.Sequential(
            nn.LayerNorm([self.hidden_size]),
            nn.Linear(self.hidden_size, 2048),
            nn.ReLU(),
            
            nn.LayerNorm([2048]),
            nn.Linear(2048,2048),
            nn.Dropout(0.5),
            nn.ReLU(),
            
            nn.LayerNorm([2048]),
            nn.Linear(2048,1024),
            nn.Dropout(0.5),
            nn.ReLU(),
            
            nn.LayerNorm([1024]),
            nn.Linear(1024,output_size),
            nn.Sigmoid()
        )
        self.criterion = nn.BCELoss()
        self.optim = torch.optim.Adam(params=self.parameters(),lr=lr)
        
        self.to(device)
        
        
        
    def init_hidden(self):
        return torch.zeros((1,self.hidden_size))

    
    def forward(self, input):
        hx = self.init_hidden().to(device)
        cx = self.init_hidden().to(device)
        for frame in input:
            x = self.conv_block1(frame.unsqueeze(0).to(device))
            x = self.overlapping_pool(x)
            x = self.conv_block2(x)
            x = self.overlapping_pool(x)
            x = self.conv_block3(x)
            x = self.conv_block4(x)
            x = self.conv_block5(x)
            x = self.overlapping_pool(x)
            x = x.view(1,self.size_after_conv)
            hx, cx = self.lstm_cell(x,(hx,cx))
            
        output = self.classifier(hx)
        return output.view(2)
        
        
        
    
if __name__=="__main__":
    EPOCHS = 200
    lr = 1e-4
    hidden_size = 512

    dataset = VideoDataset(max_frames=100)
    n_train = int(0.8 * len(dataset))
    
    train_indices = list(range(n_train))
    test_indices = list(range(n_train, len(dataset)))
    
    
    test_accuracies, test_losses, train_accuracies, train_losses = [],[],[],[]
    
    model = RCNN(hidden_size=hidden_size, output_size=2, lr=lr)
    
    for epoch in range(1,EPOCHS+1):
        dataset.change_sequence()
        train_dataset = torch.utils.data.Subset(dataset, train_indices)
        test_dataset = torch.utils.data.Subset(dataset, test_indices)
        
        model.train()
        itr = 0
        avg_loss = 0
        train_accuracy = 0
        test_accuracy = 0
        
        for i in range(len(train_dataset)):
            x, y = train_dataset[i]
            model.optim.zero_grad()
            output = model.forward(x)
            loss = model.criterion(output,y)

            avg_loss+= loss.item()
            itr +=1
            if np.argmax(output.cpu().detach().numpy()) == np.argmax(y.cpu().detach().numpy()):
                train_accuracy +=1

            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            loss.backward()
            model.optim.step()
            
        train_losses.append(avg_loss/itr)
        train_accuracies.append(train_accuracy/itr)
            
        with torch.no_grad():
            model.eval()
            n = 0
            test_loss = 0
            for i in range(len(test_dataset)):
                x, y = test_dataset[i]
                output = model.forward(x)
                    
                test_loss += model.criterion(output, y)
                
                n+= 1
                if np.argmax(output.cpu().detach().numpy()) == np.argmax(y.cpu().detach().numpy()):
                    test_accuracy += 1
                
            test_accuracies.append(test_accuracy/n)
            test_losses.append(test_loss.item()/n)
                
        print(f"EPOCH {epoch} ENDED.")
        print(f'\t\n{"-"*10}TRAIN DATASET{"-"*10}\t\nAVERAGE LOSS - {train_losses[-1]}\t\nAVERAGE ACCURACY - {train_accuracies[-1]}\n\n')
        print(f'\t\n{"-"*10}TEST DATASET{"-"*10}\t\nAVERAGE LOSS - {test_losses[-1]}\t\nAVERAGE ACCURACY - {test_accuracies[-1]}')
        print("#"*100)
        if(test_accuracies[-1] > 0.9 and train_accuracies[-1] > 0.9):
            break
                
    torch.save(model.state_dict(), f='best_video.pth')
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
    
    
    
    
    
#ПОПРОБОВАТЬ ЗАМЕНИТЬ БАТЧНОРМ В СВЁРТКЕ НА ЛЕЕРНОРМ
#СДЕЛАТЬ ХЕРНЮ, ЧТОБ КЛАССИФАЕР ПРИМЕНЯЛСЯ ТОЛЬКО К ЛАСТ ВЫХОДУ, Т Е ФОР ФРЕЙМ ИН ИНПУТ ЗАПИХНУТЬ В ФОРВАРД