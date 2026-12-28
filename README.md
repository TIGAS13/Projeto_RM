Tarefas realizadas até agora:
- Treino do PPO com a área vital a mudar de lugar a cada episódio de treino. Antes o copo fica estático e a rede estava a burlar o treino, uma vez que não aprendia a desviar-se do copo mas sim a flexionar algumas juntas permitindo-lhe desviar-se sempre do copo. Ao colocar o copo em diversas localizações aleatórias obriguei a rede a prestar atenção à posição do copo e a aprender, de facto, a desviar-se.
- O copo falso serve só para medir se a política segue o copo verdadeiro. Se o seguir, o número de colisões com o falso é maior que o verdadeiro, porque a política só vê o verdadeiro.
- O número de colisões neste novo treino já não é zero, porque o número de experiências, ambientes e localizações do copo no treino da política é muito maior e, além disso, há cerca de 6% de cenários onde não há nenhuma configuração possível que evite o copo.
- Como referido, o treino da política levou um aumento significativo: passou para 16 ambientes em vez de 4, n_steps e batch_size iguais a 512 e com muito mais decisões e episódios de treino.
- Foi também adicionada uma rampa de velocidade, já que o robô arrancava e parava bruscamente. Agora as mudanças de velocidade são muito mais suaves.
- Por fim, para tornar o projeto mais complicado, foi adicionado uma área vital com um órgão a respirar, cerca de 20 mm de respiração, o dobro de um fígado medido num artigo médico. O objetivo agora é realizar o movimento mas acautelando para o movimento da zona vital. Por causa disso foi adicionado também um filtro de segurança que evita colisões, ao notar que a ponta está muito próxima da zona vital. Caso esteja muito próxima, a ponta para e recua tentando procurar outra trajetória.

O que ainda falta fazer:
- Ainda só está na simulação. Falta ligar ao braço real e testar.
- Falta colocar uma rampa de aceleração na ponta depois de esperar para evitar a colisão.
- O filtro conhece a velocidade e posição do órgão. Num hospital isso teria que ser medido.
- 
