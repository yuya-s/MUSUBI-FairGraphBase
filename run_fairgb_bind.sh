### sample shell ###
###
###

python3 main.py --dataset credit --inprocessing fairgb --encoder gcn --optimize --metrics acc --preprocessing None --runs 5 --device 'cuda:5'
python3 main.py --dataset credit --inprocessing fairgb --encoder gat --optimize --metrics acc --preprocessing None --runs 5 --device 'cuda:5'
python3 main.py --dataset credit --inprocessing fairgb --encoder sage --optimize --metrics acc --preprocessing None --runs 5 --device 'cuda:5'
python3 main.py --dataset credit --inprocessing fairgb --encoder h2gcn --optimize --metrics acc --preprocessing None --runs 5 --device 'cuda:5'

python3 main.py --dataset credit --inprocessing fairgb --encoder gcn --optimize --metrics alpha --alpha 0.5 --preprocessing None --runs 5 --device 'cuda:5'
python3 main.py --dataset credit --inprocessing fairgb --encoder gat --optimize --metrics alpha --alpha 0.5 --preprocessing None --runs 5 --device 'cuda:5'
python3 main.py --dataset credit --inprocessing fairgb --encoder sage --optimize --metrics alpha --alpha 0.5 --preprocessing None --runs 5 --device 'cuda:5'
python3 main.py --dataset credit --inprocessing fairgb --encoder h2gcn --optimize --metrics alpha --alpha 0.5 --preprocessing None --runs 5 --device 'cuda:5'

python3 main.py --dataset credit --inprocessing fairgb --encoder gcn --optimize --metrics f1 --preprocessing None --runs 5 --device 'cuda:5'
python3 main.py --dataset credit --inprocessing fairgb --encoder gat --optimize --metrics f1 --preprocessing None --runs 5 --device 'cuda:5'
python3 main.py --dataset credit --inprocessing fairgb --encoder sage --optimize --metrics f1 --preprocessing None --runs 5 --device 'cuda:5'
python3 main.py --dataset credit --inprocessing fairgb --encoder h2gcn --optimize --metrics f1 --preprocessing None --runs 5 --device 'cuda:5'


python3 main.py --dataset bail --inprocessing fairgb --encoder gcn --optimize --metrics acc --preprocessing None --runs 5 --device 'cuda:5'
python3 main.py --dataset bail --inprocessing fairgb --encoder gat --optimize --metrics acc --preprocessing None --runs 5 --device 'cuda:5'
python3 main.py --dataset bail --inprocessing fairgb --encoder sage --optimize --metrics acc --preprocessing None --runs 5 --device 'cuda:5'
python3 main.py --dataset bail --inprocessing fairgb --encoder h2gcn --optimize --metrics acc --preprocessing None --runs 5 --device 'cuda:5'

python3 main.py --dataset bail --inprocessing fairgb --encoder gcn --optimize --metrics alpha --alpha 0.5 --preprocessing None --runs 5 --device 'cuda:5'
python3 main.py --dataset bail --inprocessing fairgb --encoder gat --optimize --metrics alpha --alpha 0.5 --preprocessing None --runs 5 --device 'cuda:5'
python3 main.py --dataset bail --inprocessing fairgb --encoder sage --optimize --metrics alpha --alpha 0.5 --preprocessing None --runs 5 --device 'cuda:5'
python3 main.py --dataset bail --inprocessing fairgb --encoder h2gcn --optimize --metrics alpha --alpha 0.5 --preprocessing None --runs 5 --device 'cuda:5'

python3 main.py --dataset bail --inprocessing fairgb --encoder gcn --optimize --metrics f1 --preprocessing None --runs 5 --device 'cuda:5'
python3 main.py --dataset bail --inprocessing fairgb --encoder gat --optimize --metrics f1 --preprocessing None --runs 5 --device 'cuda:5'
python3 main.py --dataset bail --inprocessing fairgb --encoder sage --optimize --metrics f1 --preprocessing None --runs 5 --device 'cuda:5'
python3 main.py --dataset bail --inprocessing fairgb --encoder h2gcn --optimize --metrics f1 --preprocessing None --runs 5 --device 'cuda:5'


python3 main.py --dataset pokec_n --inprocessing fairgb --encoder gcn --optimize --metrics acc --preprocessing None --runs 5 --device 'cuda:5'
python3 main.py --dataset pokec_n --inprocessing fairgb --encoder gat --optimize --metrics acc --preprocessing None --runs 5 --device 'cuda:5'
python3 main.py --dataset pokec_n --inprocessing fairgb --encoder sage --optimize --metrics acc --preprocessing None --runs 5 --device 'cuda:5'
python3 main.py --dataset pokec_n --inprocessing fairgb --encoder h2gcn --optimize --metrics acc --preprocessing None --runs 5 --device 'cuda:5'

python3 main.py --dataset pokec_n --inprocessing fairgb --encoder gcn --optimize --metrics alpha --alpha 0.5 --preprocessing None --runs 5 --device 'cuda:5'
python3 main.py --dataset pokec_n --inprocessing fairgb --encoder gat --optimize --metrics alpha --alpha 0.5 --preprocessing None --runs 5 --device 'cuda:5'
python3 main.py --dataset pokec_n --inprocessing fairgb --encoder sage --optimize --metrics alpha --alpha 0.5 --preprocessing None --runs 5 --device 'cuda:5'
python3 main.py --dataset pokec_n --inprocessing fairgb --encoder h2gcn --optimize --metrics alpha --alpha 0.5 --preprocessing None --runs 5 --device 'cuda:5'

python3 main.py --dataset pokec_n --inprocessing fairgb --encoder gcn --optimize --metrics f1 --preprocessing None --runs 5 --device 'cuda:5'
python3 main.py --dataset pokec_n --inprocessing fairgb --encoder gat --optimize --metrics f1 --preprocessing None --runs 5 --device 'cuda:5'
python3 main.py --dataset pokec_n --inprocessing fairgb --encoder sage --optimize --metrics f1 --preprocessing None --runs 5 --device 'cuda:5'
python3 main.py --dataset pokec_n --inprocessing fairgb --encoder h2gcn --optimize --metrics f1 --preprocessing None --runs 5 --device 'cuda:5'


python3 main.py --dataset pokec_z --inprocessing fairgb --encoder gcn --optimize --metrics acc --preprocessing None --runs 5 --device 'cuda:5'
python3 main.py --dataset pokec_z --inprocessing fairgb --encoder gat --optimize --metrics acc --preprocessing None --runs 5 --device 'cuda:5'
python3 main.py --dataset pokec_z --inprocessing fairgb --encoder sage --optimize --metrics acc --preprocessing None --runs 5 --device 'cuda:5'
python3 main.py --dataset pokec_z --inprocessing fairgb --encoder h2gcn --optimize --metrics acc --preprocessing None --runs 5 --device 'cuda:5'

python3 main.py --dataset pokec_z --inprocessing fairgb --encoder gcn --optimize --metrics alpha --alpha 0.5 --preprocessing None --runs 5 --device 'cuda:5'
python3 main.py --dataset pokec_z --inprocessing fairgb --encoder gat --optimize --metrics alpha --alpha 0.5 --preprocessing None --runs 5 --device 'cuda:5'
python3 main.py --dataset pokec_z --inprocessing fairgb --encoder sage --optimize --metrics alpha --alpha 0.5 --preprocessing None --runs 5 --device 'cuda:5'
python3 main.py --dataset pokec_z --inprocessing fairgb --encoder h2gcn --optimize --metrics alpha --alpha 0.5 --preprocessing None --runs 5 --device 'cuda:5'

python3 main.py --dataset pokec_z --inprocessing fairgb --encoder gcn --optimize --metrics f1 --preprocessing None --runs 5 --device 'cuda:5'
python3 main.py --dataset pokec_z --inprocessing fairgb --encoder gat --optimize --metrics f1 --preprocessing None --runs 5 --device 'cuda:5'
python3 main.py --dataset pokec_z --inprocessing fairgb --encoder sage --optimize --metrics f1 --preprocessing None --runs 5 --device 'cuda:5'
python3 main.py --dataset pokec_z --inprocessing fairgb --encoder h2gcn --optimize --metrics f1 --preprocessing None --runs 5 --device 'cuda:5'


#python3 main.py --dataset pokec_n --inprocessing vanilla --encoder gcn --optimize --metrics acc --preprocessing bind --runs 5 --device 'cuda:5'
python3 main.py --dataset pokec_n --inprocessing vanilla --encoder gat --optimize --metrics acc --preprocessing bind --runs 5 --device 'cuda:5'
python3 main.py --dataset pokec_n --inprocessing vanilla --encoder sage --optimize --metrics acc --preprocessing bind --runs 5 --device 'cuda:5'
python3 main.py --dataset pokec_n --inprocessing vanilla --encoder h2gcn --optimize --metrics acc --preprocessing bind --runs 5 --device 'cuda:5'

python3 main.py --dataset pokec_n --inprocessing vanilla --encoder gcn --optimize --metrics alpha --alpha 0.5 --preprocessing bind --runs 5 --device 'cuda:5'
python3 main.py --dataset pokec_n --inprocessing vanilla --encoder gat --optimize --metrics alpha --alpha 0.5 --preprocessing bind --runs 5 --device 'cuda:5'
python3 main.py --dataset pokec_n --inprocessing vanilla --encoder sage --optimize --metrics alpha --alpha 0.5 --preprocessing bind --runs 5 --device 'cuda:5'
python3 main.py --dataset pokec_n --inprocessing vanilla --encoder h2gcn --optimize --metrics alpha --alpha 0.5 --preprocessing bind --runs 5 --device 'cuda:5'

python3 main.py --dataset pokec_n --inprocessing vanilla --encoder gcn --optimize --metrics f1 --preprocessing bind --runs 5 --device 'cuda:5'
python3 main.py --dataset pokec_n --inprocessing vanilla --encoder gat --optimize --metrics f1 --preprocessing bind --runs 5 --device 'cuda:5'
python3 main.py --dataset pokec_n --inprocessing vanilla --encoder sage --optimize --metrics f1 --preprocessing bind --runs 5 --device 'cuda:5'
python3 main.py --dataset pokec_n --inprocessing vanilla --encoder h2gcn --optimize --metrics f1 --preprocessing bind --runs 5 --device 'cuda:5'


python3 main.py --dataset pokec_z --inprocessing vanilla --encoder gcn --optimize --metrics acc --preprocessing bind --runs 5 --device 'cuda:5'
python3 main.py --dataset pokec_z --inprocessing vanilla --encoder gat --optimize --metrics acc --preprocessing bind --runs 5 --device 'cuda:5'
python3 main.py --dataset pokec_z --inprocessing vanilla --encoder sage --optimize --metrics acc --preprocessing bind --runs 5 --device 'cuda:5'
python3 main.py --dataset pokec_z --inprocessing vanilla --encoder h2gcn --optimize --metrics acc --preprocessing bind --runs 5 --device 'cuda:5'

python3 main.py --dataset pokec_z --inprocessing vanilla --encoder gcn --optimize --metrics alpha --alpha 0.5 --preprocessing bind --runs 5 --device 'cuda:5'
python3 main.py --dataset pokec_z --inprocessing vanilla --encoder gat --optimize --metrics alpha --alpha 0.5 --preprocessing bind --runs 5 --device 'cuda:5'
python3 main.py --dataset pokec_z --inprocessing vanilla --encoder sage --optimize --metrics alpha --alpha 0.5 --preprocessing bind --runs 5 --device 'cuda:5'
python3 main.py --dataset pokec_z --inprocessing vanilla --encoder h2gcn --optimize --metrics alpha --alpha 0.5 --preprocessing bind --runs 5 --device 'cuda:5'

python3 main.py --dataset pokec_z --inprocessing vanilla --encoder gcn --optimize --metrics f1 --preprocessing bind --runs 5 --device 'cuda:5'
python3 main.py --dataset pokec_z --inprocessing vanilla --encoder gat --optimize --metrics f1 --preprocessing bind --runs 5 --device 'cuda:5'
python3 main.py --dataset pokec_z --inprocessing vanilla --encoder sage --optimize --metrics f1 --preprocessing bind --runs 5 --device 'cuda:5'
python3 main.py --dataset pokec_z --inprocessing vanilla --encoder h2gcn --optimize --metrics f1 --preprocessing bind --runs 5 --device 'cuda:5'
