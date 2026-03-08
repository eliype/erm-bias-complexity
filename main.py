
import numpy as np
import pickle as pickle
from matplotlib import pyplot as plt

true_data = pickle.load(open("data.pkl","rb"))


def Lemp(n,games_id,prophet):

    games_id_scores = true_data["train_set"][games_id]
    sum_of_errors = np.sum(~(games_id_scores == prophet))

    return sum_of_errors / n

def ERM(n,games_id,prophets_sets,k):

    prophets = np.ones(prophets_sets.shape[0])

    for i in k:
        prophets[i] = Lemp(n,games_id,prophets_sets[i])

    return np.random.choice(np.where(prophets == np.min(prophets))[0])

def test_set(prophet_set):

    games_id_scores = true_data["test_set"]
    sum_of_errors = np.sum(~(games_id_scores == prophet_set))

    return sum_of_errors / games_id_scores.shape[0]

def Scenario_1():
    """
    Question 1.
    2 Prophets 1 Game.
    You may change the input & output parameters of the function as you wish.
    """
    ############### YOUR CODE GOES HERE ###############
    n = 1

    with open("scenario_one_and_two_prophets.pkl", "rb") as file:
        data = pickle.load(file)
        best_prophet = 0
        test_set_average = 0
        approximation_error_average = 0
        estimated_error_average = 0

        for i in range(100):
            game_id = np.random.randint(0,10000)
            erm_prophet = ERM(n,game_id,data["train_set"][:,game_id],range(data["train_set"].shape[0]))
            best_prophet += erm_prophet
            test_set_value = test_set(data["test_set"][erm_prophet])
            test_set_average += test_set_value
            approximation_error = np.min(data["true_risk"])
            estimation_error = data["true_risk"][erm_prophet] - approximation_error
            approximation_error_average += approximation_error
            estimated_error_average += estimation_error

        best_prophet = 100 - best_prophet
        print("     the test error average: ",test_set_average/100)
        print("     amount of experiments it chose the best prophet: ", best_prophet)
        print("     the approximation error average: ", approximation_error_average/100)
        print("     the estimation error average: ", estimated_error_average/100)


def Scenario_2():
    """
    Question 2.
    2 Prophets 10 Games.
    You may change the input & output parameters of the function as you wish.
    """
    ############### YOUR CODE GOES HERE ###############
    n = 10

    with open("scenario_one_and_two_prophets.pkl", "rb") as file:
        data = pickle.load(file)
        best_prophet = 0
        test_set_average = 0
        approximation_error_average = 0
        estimated_error_average = 0

        for i in range(100):
            game_id = np.random.randint(0,10000,n)
            erm_prophet = ERM(n,game_id,data["train_set"][:,game_id],range(data["train_set"].shape[0]))
            best_prophet += erm_prophet
            test_set_value = test_set(data["test_set"][erm_prophet])
            test_set_average += test_set_value
            approximation_error = np.min(data["true_risk"])
            estimation_error = data["true_risk"][erm_prophet] - approximation_error
            approximation_error_average += approximation_error
            estimated_error_average += estimation_error

        best_prophet = 100 - best_prophet
        print("     the test error average: ",test_set_average/100)
        print("     amount of experiments it chose the best prophet: ", best_prophet)
        print("     the approximation error average: ", approximation_error_average / 100)
        print("     the estimation error average: ", estimated_error_average / 100)




def Scenario_3():
    """
    Question 3.
    500 Prophets 10 Games.
    You may change the input & output parameters of the function as you wish.
    """
    ############### YOUR CODE GOES HERE ###############
    n = 10

    with open("scenario_three_and_four_prophets.pkl", "rb") as file:
        data = pickle.load(file)

        test_set_average = 0
        approximation_error_average = 0
        estimated_error_average = 0

        best_prophet = 0
        best_prophet_index = np.argmin(data["true_risk"])
        almost_best_prophet = 0
        for i in range(100):

            game_id = np.random.randint(0, 10000, n)
            erm_prophet = ERM(n, game_id, data["train_set"][:, game_id],range(data["train_set"].shape[0]))
            if erm_prophet == best_prophet_index:
                best_prophet += 1
            elif data["true_risk"][erm_prophet] < data["true_risk"][best_prophet_index] * 1.01:
                almost_best_prophet += 1
            test_set_value = test_set(data["test_set"][erm_prophet])
            test_set_average += test_set_value
            approximation_error = np.min(data["true_risk"])
            estimation_error = data["true_risk"][erm_prophet] - approximation_error
            approximation_error_average += approximation_error
            estimated_error_average += estimation_error

        print("     the test error average: ", test_set_average / 100)
        print("     amount of experiments it chose the best prophet: ", best_prophet)
        print("     amount of experiments it a chose a prophet that was not 1% worse than the best prophet: ", almost_best_prophet)
        print("     the approximation error average: ", approximation_error_average / 100)
        print("     the estimation error average: ", estimated_error_average / 100)
        print("     if the error rates were uniformly distributed between [0, 0.5] instead of [0, 1] the approximation\n "
              "error average will cannot know because we always choose the same class of prophets, say there can be a bigger\n"
              "or smaller bias. about the estimation error average i think it will get smaller because there is more chance\n"
              "to chose a prophet that is closer to the bias.")


def Scenario_4():
    """
    Question 4.
    500 Prophets 1000 Games.
    You may change the input & output parameters of the function as you wish.
    """
    ############### YOUR CODE GOES HERE ###############
    n = 1000

    with open("scenario_three_and_four_prophets.pkl", "rb") as file:
        data = pickle.load(file)
        test_set_average = 0
        approximation_error_average = 0
        estimated_error_average = 0

        best_prophet = 0
        best_prophet_index = np.argmin(data["true_risk"])
        almost_best_prophet = 0
        for i in range(100):
            game_id = np.random.randint(0, 10000, n)
            erm_prophet = ERM(n, game_id, data["train_set"][:, game_id],range(data["train_set"].shape[0]))
            if erm_prophet == best_prophet_index:
                best_prophet += 1
            elif data["true_risk"][erm_prophet] < data["true_risk"][best_prophet_index] * 1.01:
                almost_best_prophet += 1
            test_set_value = test_set(data["test_set"][erm_prophet])
            test_set_average += test_set_value
            approximation_error = np.min(data["true_risk"])
            estimation_error = data["true_risk"][erm_prophet] - approximation_error
            approximation_error_average += approximation_error
            estimated_error_average += estimation_error

        print("the test error average: ", test_set_average / 100)
        print("amount of experiments it chose the best prophet: ", best_prophet)
        print("amount of experiments it a prophet that was not 1% worse than the best prophet: ", almost_best_prophet)
        print("the approximation error average: ", approximation_error_average / 100)
        print("the estimation error average: ", estimated_error_average / 100)


def Scenario_5():
    """
    Question 5.
    School of Prophets.
    You may change the input & output parameters of the function as you wish.
    """
    ############### YOUR CODE GOES HERE ###############
    with open("scenario_five_prophets.pkl", "rb") as file:
        data = pickle.load(file)
        value_table =[]

        for k in [2,5,10,50]:
            single_row = []

            for m in [1,10,50,1000]:
                single_row.append(scenario_5_helper(data, m, k))

            single_row.insert(0, k)
            value_table.append(single_row)

    columns = ("K/M", "1", "10","50","1000")
    fig, ax = plt.subplots()
    ax.axis('off')
    table = ax.table(cellText=value_table,colLabels=columns, loc='center')
    table.scale(1.2, 2)
    table.set_fontsize(30)

    plt.show()




def scenario_5_helper(data,m,k):

    test_set_average = 0
    approximation_error_average = 0
    estimated_error_average = 0

    for i in range(1):

        game_id = np.random.randint(0, 10000, m)
        prophets_id = np.random.randint(0, 1000, k)
        erm_prophet = ERM(m, game_id, data["train_set"][:, game_id],prophets_id)
        test_set_value = test_set(data["test_set"][erm_prophet])
        test_set_average += test_set_value
        approximation_error = np.min(data["true_risk"][prophets_id])
        estimation_error = data["true_risk"][erm_prophet] - approximation_error
        approximation_error_average += approximation_error
        estimated_error_average += estimation_error


    return [round(float(test_set_average/1),3), round(float(approximation_error_average/1),3), round(float(estimated_error_average/1),3)]


def Scenario_6():
    """
    Question 6.
    The Bias-Variance Tradeoff.
    You may change the input & output parameters of the function as you wish.
    """
    ############### YOUR CODE GOES HERE ###############
    n = 10
    test_set_average1,test_set_average2 = 0,0
    approximation_error_average1,approximation_error_average2 = 0,0
    estimation_error1,estimation_error2 = np.array([]),np.array([])

    with open("scenario_six_prophets.pkl", "rb") as file:
        data = pickle.load(file)

        for i in range(100):
            game_id = np.random.randint(0, 10000, n)

            erm_hypothesis1 = ERM(n,game_id,data["hypothesis1"]["train_set"][:, game_id],range(data["hypothesis1"]["train_set"].shape[0]))
            erm_hypothesis2 = ERM(n,game_id,data["hypothesis2"]["train_set"][:, game_id],range(data["hypothesis2"]["train_set"].shape[0]))

            test_set_value1 = test_set(data["hypothesis1"]["test_set"][erm_hypothesis1])
            test_set_value2 = test_set(data["hypothesis2"]["test_set"][erm_hypothesis2])
            test_set_average1 += test_set_value1
            test_set_average2 += test_set_value2
            approximation_error1 = np.min(data["hypothesis1"]["true_risk"])
            approximation_error2 = np.min(data["hypothesis2"]["true_risk"])
            estimation_error1 = np.append(estimation_error1 , data["hypothesis1"]["true_risk"][erm_hypothesis1] - approximation_error1)
            estimation_error2 = np.append(estimation_error2 , data["hypothesis2"]["true_risk"][erm_hypothesis2] - approximation_error2)
            approximation_error_average1 += approximation_error1
            approximation_error_average2 += approximation_error2

        print("                          hypothesis1 ,       hypothesis2")
        print("the test error average: ", test_set_average1 / 100 , " , ",  test_set_average2 / 100)
        print("the approximation error average: ", approximation_error_average1 / 100," , " ,approximation_error_average2 / 100)
        print("the estimation error average: ", np.mean(estimation_error1) , " , ", np.mean(estimation_error2))

        hist = plt.hist([estimation_error1,estimation_error2],30,color= ["blue","orange"],edgecolor = "black")
        plt.title("Histogram of estimation errors")
        plt.legend(labels=["hypothesis1","hypothesis2"],loc="upper right")
        plt.show()



def pac_by_epsilon(x):

    return (2*np.log2(2*100 / 0.01))/x

def pac_by_delta(x):

    return (2*np.log2(2*100 / x))/0.05

def pac_plot():

    #graph by epsilon
    x = np.linspace(0.01, 0.2, 100)  # 100 points from 0 to 10
    y = pac_by_epsilon(x)

    plt.plot(x, y, label='pac_by_epsilon')
    plt.xlabel('epsilon')
    plt.ylabel('m')
    plt.legend()
    plt.grid(True)
    plt.show()

    # graph by delta
    x = np.linspace(0.0001, 0.1, 100)  # 100 points from 0 to 10
    y = pac_by_delta(x)

    plt.plot(x, y, label='pac_by_delta')
    plt.xlabel('delta')
    plt.ylabel('m')
    plt.legend()
    plt.grid(True)
    plt.show()

if __name__ == '__main__':
    

    print(f'Scenario 1 Results:')
    Scenario_1()
    print()

    print(f'Scenario 2 Results:')
    Scenario_2()
    print()

    print(f'Scenario 3 Results:')
    Scenario_3()
    print()

    print(f'Scenario 4 Results:')
    Scenario_4()
    print()

    print(f'Scenario 5 Results:')
    Scenario_5()

    print(f'Scenario 6 Results:')
    Scenario_6()

    print(f'PAC plot Results:')
    pac_plot()